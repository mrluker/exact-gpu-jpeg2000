"""Structural differential fuzzing: the codestream's and the JP2 file's structure, not its bits, against OpenJPEG.

python bench/struct_fuzz.py --out <json> [--cases 10000] [--seed 1] [--workers 2] [--timeout 30] [--seeds <dir>]
                            [--src <the library's src folder>]

Seeds: the self-check codestreams (1, 6 and 9 tiles) and any .j2k/.jp2 in --seeds, each also wrapped as a JP2 file.
Each case parses a seed into its main header, its tile-parts (Isot, TPsot, TNsot, header, data) and what follows, and
applies structural edits, with every Psot recomputed unless an edit sets it to 0. The end-of-codestream edits are drawn
each on its own, so that they combine (the last Psot 0: 35%, TNsot 0 on every tile-part: 35%, a tail: 50%, an EOC
edit: 25%); then up to two others, drawn uniformly (at least one when no end edit was drawn):
- append bytes or boxes after the jp2c box, inside jp2c after EOC, or after EOC under a jp2c with LBox 0;
- set the last tile-part's Psot to 0;
- change a tile-part's TNsot, TPsot or tile index;
- drop, duplicate or move EOC;
- split a tile-part's data in two tile-parts, merge two tile-parts of a tile, or swap two tile-parts;
- add a tile-part with an SOD and no data;
- truncate at a marker;
- insert an unknown marker segment in the main or a tile-part header;
- add or duplicate a TLM, PLM, PPM, PLT or PPT marker segment;
- add a TLM listing the tile-parts, then split one tile-part in two (TNsot 0 on that tile, mostly): the tile has
  more tile-parts than the TLM lists, the class on which OpenJPEG 2.5.4 writes past the end of a heap buffer.
Then the case is decoded with the GPU route forced (cpu_below=0), with decode()'s own choice, with gpu=False, and in a
decode_batch with a known-good file. Each result must be OpenJPEG 2.5.4's at the thread count of the route that
produced it: the same components, shapes and samples, or a refusal where OpenJPEG refuses. The GPU route is compared
with one thread. A CPU-route result is compared with Image.cpu_threads where the library records it, else with all
CPU threads or one (decode()'s router uses either). Findings: a result unlike OpenJPEG's, an image where OpenJPEG
fails, a refusal where it decodes (unless the size guard refuses, "the header claims"), any other exception, a crash
or a hang (--timeout seconds), and a known-good neighbour decoded wrongly. A case on which OpenJPEG would write past a
buffer (the predicate _tpindex.py, loaded from this file's own tree, so that --src can name an older library) is not
decoded by OpenJPEG here: every route must refuse it with DecodeError. Exit status 1 on any finding, or when fewer
cases were judged than asked.
"""
import argparse
import base64
import json
import multiprocessing as mp
import os
import random
import struct
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
OTHER_EDITS = ["tnsot", "tpsot", "isot", "split", "merge", "swap", "empty_sod", "truncate", "unknown_main",
               "unknown_tile", "tlm", "plm", "ppm", "plt", "ppt", "tlm_short"]
TPINDEX = os.path.join(HERE, "..", "src", "exact_gpu_jpeg2000", "_tpindex.py")


# ---- structure ----------------------------------------------------------------------------------------------------

def be16(b, o):
    return (b[o] << 8) | b[o + 1]


def be32(b, o):
    return struct.unpack_from(">I", b, o)[0]


def split_codestream(cs):
    """(main header, [tile-part dicts], has EOC, bytes after EOC) of a well-formed codestream."""
    o = 2
    while be16(cs, o) != 0xFF90:
        o += 2 + be16(cs, o + 2)
    main = cs[:o]
    parts = []
    while o + 12 <= len(cs) and be16(cs, o) == 0xFF90:
        isot, psot, tpsot, tnsot = be16(cs, o + 4), be32(cs, o + 6), cs[o + 10], cs[o + 11]
        end = len(cs) if psot == 0 else o + psot
        q = o + 12
        while be16(cs, q) != 0xFF93:
            q += 2 + be16(cs, q + 2)
        q += 2
        parts.append({"isot": isot, "tpsot": tpsot, "tnsot": tnsot, "hdr": cs[o + 12:q], "data": cs[q:end],
                      "psot0": False})
        o = end
    eoc = o + 2 <= len(cs) and be16(cs, o) == 0xFFD9
    return main, parts, eoc, cs[o + 2:] if eoc else cs[o:]


def join_codestream(main, parts, eoc, after, eoc_at=None):
    out = bytearray(main)
    for i, p in enumerate(parts):
        if eoc and eoc_at == i:
            out += b"\xff\xd9"
        body = p["hdr"] + p["data"]
        psot = 0 if p["psot0"] else 12 + len(body)
        out += struct.pack(">HHHIBB", 0xFF90, 10, p["isot"] & 0xFFFF, psot, p["tpsot"] & 0xFF, p["tnsot"] & 0xFF)
        out += body
    if eoc and eoc_at is None:
        out += b"\xff\xd9"
    return bytes(out) + after


def box(t, body=b"", length=None):
    return struct.pack(">I", 8 + len(body) if length is None else length) + t + body


def jp2_wrap(cs, ref, jp2c_len0=False, after_box=b""):
    """A JP2 file around cs (ref: OpenJPEG's decode of cs, for the ihdr box)."""
    c0 = ref.comps[0]
    prec = ref.info[0]["prec"]
    ihdr = box(b"ihdr", struct.pack(">IIHBBBB", c0.shape[0], c0.shape[1], len(ref.comps), (prec - 1) & 0x7F, 7, 0, 0))
    colr = box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16 if len(ref.comps) >= 3 else 17))
    return (box(b"jP  ", b"\r\n\x87\n") + box(b"ftyp", b"jp2 \0\0\0\0jp2 ") + box(b"jp2h", ihdr + colr)
            + box(b"jp2c", cs, length=0 if jp2c_len0 else None) + after_box)


def segment(code, body):
    return struct.pack(">HH", code, 2 + len(body)) + body


def junk(rng):
    k = rng.choice(["bytes", "xml", "uuid", "ftyp", "bad_len", "xl0", "zeros", "colr2", "second"])
    if k == "bytes":
        return bytes(rng.randrange(256) for _ in range(rng.choice([1, 3, 7, 8, 13, 40])))
    if k == "xml":
        return box(b"xml ", b"<a/>")
    if k == "uuid":
        return box(b"uuid", bytes(16))
    if k == "ftyp":
        return box(b"ftyp", b"jp2 \0\0\0\0jp2 ")
    if k == "bad_len":
        return struct.pack(">I", rng.choice([2, 5, 7, 1 << 20])) + b"free" + b"x" * 4
    if k == "xl0":
        return struct.pack(">I", 1) + b"free" + bytes(8)
    if k == "zeros":
        return bytes(rng.choice([8, 16, 64]))
    if k == "colr2":
        return box(b"colr", b"\x01\x00")
    return box(b"jP  ", b"\r\n\x87\n")


def make_case(seed_cs, seed_ref, rng):
    """One structural mutation of a seed: (bytes, [edits]). The end-of-codestream edits are drawn each on its own
    (so they combine): the last tile-part's Psot 0, TNsot 0 on every tile-part, a tail (after jp2c, inside jp2c
    after EOC, or under a jp2c with LBox 0), an EOC edit; then up to two other structural edits."""
    main, parts, eoc, after = split_codestream(seed_cs)
    parts = [dict(p) for p in parts]
    edits, eoc_at, place, tail = [], None, None, b""
    wrap = rng.random() < 0.6
    if parts and rng.random() < 0.35:
        parts[-1]["psot0"] = True
        edits.append("psot0")
    if parts and rng.random() < 0.35:
        for p in parts:
            p["tnsot"] = 0
        edits.append("tnsot0")
    if rng.random() < 0.5:
        place = rng.choice(["after_box", "inside", "lbox0"]) if wrap else "inside"
        tail = junk(rng)
        edits.append("tail:" + place)
    if rng.random() < 0.25:
        e = rng.choice(["eoc_drop", "eoc_dup", "eoc_move"])
        edits.append(e)
        if e == "eoc_drop":
            eoc = False
        elif e == "eoc_dup":
            after = b"\xff\xd9" + after
        elif parts:
            eoc, eoc_at = True, rng.randrange(len(parts))
    for _ in range(rng.randint(0 if edits else 1, 2)):
        e = rng.choice(OTHER_EDITS)
        edits.append(e)
        if e in ("tnsot", "tpsot", "isot") and parts:
            p = rng.choice(parts)
            p[e] = rng.choice([0, 1, 2, p[e] + 1, max(p[e] - 1, 0), 255 if e != "isot" else len(parts) + 3])
        elif e == "split" and parts:
            i = rng.randrange(len(parts))
            p = parts[i]
            if len(p["data"]) >= 2:
                cut = rng.randrange(1, len(p["data"]))
                q = dict(p, hdr=b"\xff\x93", data=p["data"][cut:], tpsot=p["tpsot"] + 1, psot0=False)
                p["data"] = p["data"][:cut]
                parts.insert(i + 1, q)
        elif e == "merge" and len(parts) >= 2:
            i = rng.randrange(len(parts) - 1)
            parts[i]["data"] += parts[i + 1]["data"]
            psot0 = parts[i + 1]["psot0"]
            del parts[i + 1]
            parts[i]["psot0"] = parts[i]["psot0"] or psot0
        elif e == "swap" and len(parts) >= 2:
            i, j = rng.sample(range(len(parts)), 2)
            parts[i], parts[j] = parts[j], parts[i]
        elif e == "empty_sod" and parts:
            p = rng.choice(parts)
            parts.insert(rng.randrange(len(parts)), dict(p, hdr=b"\xff\x93", data=b"", tpsot=p["tpsot"] + 1,
                                                         psot0=False))
        elif e == "truncate":
            cuts = [len(main)] + [len(main) + 12 * k for k in range(1, len(parts) + 1)]
            data = join_codestream(main, parts, eoc, after, eoc_at)
            return finish(data[:rng.choice(cuts)], seed_ref, rng, wrap, place, tail), edits
        elif e == "unknown_main":
            siz_end = 4 + be16(main, 4)
            main = main[:siz_end] + segment(rng.choice([0xFF6A, 0xFF70, 0xFF7F, 0xFF4E]), b"\x00\x01") + main[siz_end:]
        elif e == "unknown_tile" and parts:
            p = rng.choice(parts)
            p["hdr"] = segment(rng.choice([0xFF6A, 0xFF70, 0xFF7F]), b"\x00\x01") + p["hdr"]
        elif e == "tlm":
            main = main + segment(0xFF55, bytes([0, 0x50]) + b"".join(struct.pack(">HI", k, 100) for k in range(len(parts))))
        elif e == "plm":
            main = main + segment(0xFF57, bytes([0, 1, 0x02]))
        elif e == "ppm":
            main = main + segment(0xFF60, bytes([0]) + struct.pack(">I", 1) + b"\x00")
        elif e == "plt" and parts:
            p = rng.choice(parts)
            p["hdr"] = segment(0xFF58, bytes([0, 0x02])) + p["hdr"]
        elif e == "ppt" and parts:
            p = rng.choice(parts)
            p["hdr"] = segment(0xFF61, bytes([0, 0x00])) + p["hdr"]
        elif e == "tlm_short" and parts:
            # a TLM (ST 2, SP 1) listing the tile-parts as they are, then one split in two: its tile has one more
            # tile-part than the TLM lists; TNsot 0 on that tile's tile-parts (80%), else their count
            main = main + segment(0xFF55, bytes([0, 0x60]) + b"".join(
                struct.pack(">HI", q["isot"] & 0xFFFF, 12 + len(q["hdr"]) + len(q["data"])) for q in parts))
            i = rng.randrange(len(parts))
            p = parts[i]
            cut = rng.randint(0, len(p["data"]))
            parts.insert(i + 1, dict(p, hdr=b"\xff\x93", data=p["data"][cut:]))
            p["data"], p["psot0"] = p["data"][:cut], False
            tile = [q for q in parts if q["isot"] == p["isot"]]
            zero = rng.random() < 0.8
            for k, q in enumerate(tile):
                q["tpsot"], q["tnsot"] = k, 0 if zero else len(tile)
    for k, p in enumerate(parts):                       # (only the last tile-part can have Psot 0)
        if k != len(parts) - 1:
            p["psot0"] = False
    data = join_codestream(main, parts, eoc, after, eoc_at)
    return finish(data, seed_ref, rng, wrap, place, tail), edits


def finish(cs, ref, rng, wrap, place, tail):
    if not wrap:
        return cs + (tail if place else b"")
    if place == "after_box":
        return jp2_wrap(cs, ref, after_box=tail)
    if place == "lbox0":
        return jp2_wrap(cs + tail, ref, jp2c_len0=True)
    return jp2_wrap(cs + (tail if place else b""), ref)


# ---- judging -------------------------------------------------------------------------------------------------------

def worker(conn, src, seeds_dir, rng_seed):
    os.environ.setdefault("EJ2K_NO_MEASURE", "1")
    sys.path.insert(0, src)
    import importlib.util
    import numpy as np
    import exact_gpu_jpeg2000 as ej
    from exact_gpu_jpeg2000 import _openjpeg, _selfcheck_data
    spec = importlib.util.spec_from_file_location("struct_fuzz_tpindex", TPINDEX)
    tpindex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tpindex)
    seeds = [base64.b64decode(c[3]) for c in _selfcheck_data.CASES if not c[0].startswith("ht_")]
    if seeds_dir:
        for f in sorted(os.listdir(seeds_dir)):
            if f.endswith((".j2k", ".j2c")):
                seeds.append(open(os.path.join(seeds_dir, f), "rb").read())
    refs = [_openjpeg.decode(s) for s in seeds]
    good = seeds[0]
    good_ref = refs[0]
    mt = os.cpu_count() or 1
    cache = {}

    def ref_at(data, t):
        if (id(data), t) not in cache:
            try:
                cache[(id(data), t)] = _openjpeg.decode(data, threads=t)
            except _openjpeg.OpenJPEGError as e:
                cache[(id(data), t)] = e
        return cache[(id(data), t)]

    def same(img, ref):
        return len(img.components) == len(ref.comps) and all(
            np.asarray(a).shape == b.shape and np.array_equal(np.asarray(a).astype(np.int64), b)
            for a, b in zip(img.components, ref.comps))

    def refused(name, msg, data):
        """A refusal is OpenJPEG's when OpenJPEG fails on one or all CPU threads (its verdict can depend on the
        count), or the size guard's."""
        if "the header claims" in msg:
            return None
        if any(isinstance(ref_at(data, t), Exception) for t in (1, mt)):
            return None
        return f"{name}: refused ({msg[:120]}) where OpenJPEG decodes"

    def judge(name, call, data, overflow=False):
        try:
            img = call()
        except ej.DecodeError as e:
            if overflow:
                return None if "refused" in str(e) else f"{name}: an error other than the refusal ({str(e)[:120]})"
            return refused(name, str(e), data)
        except Exception:                                   # noqa: BLE001
            return f"{name}: {traceback.format_exc()[-400:]}"
        if overflow:
            return f"{name}: {img.path} route image where OpenJPEG would write past a heap buffer"
        if img.path == "gpu":
            counts = [1]
        else:
            ct = getattr(img, "cpu_threads", None)
            counts = [ct] if ct else [mt, 1]
        errs = []
        for t in counts:
            r = ref_at(data, t)
            if isinstance(r, Exception):
                errs.append(f"OpenJPEG on {t} thread(s) fails ({str(r)[:80]})")
            elif same(img, r):
                return None
            else:
                errs.append(f"differs from OpenJPEG on {t} thread(s)")
        return f"{name}: {img.path} route image, " + "; ".join(errs)

    ej.decode(good, cpu_below=0, to_host=True)                 # (device check, self-check, kernels compiled)
    conn.send(("ready", None, None))
    while True:
        idx = conn.recv()
        if idx is None:
            return
        rng = random.Random(rng_seed * 1_000_003 + idx)
        si = rng.randrange(len(seeds))
        cache.clear()
        conn.send(("stage", idx, "make"))
        rec = {"case": idx, "seed": si}
        try:
            data, edits = make_case(seeds[si], refs[si], rng)
        except Exception:                                   # noqa: BLE001
            rec.update(status="skipped", detail=traceback.format_exc()[-200:])
            conn.send(("done", idx, rec))
            continue
        rec.update(edits=edits, bytes=len(data), jp2=data[:4] == b"\x00\x00\x00\x0c")
        overflow = tpindex.openjpeg_overflow(data) is not None
        conn.send(("stage", idx, "decode"))
        found = []
        for name, call in (("gpu-forced", lambda: ej.decode(data, cpu_below=0, to_host=True)),
                           ("auto", lambda: ej.decode(data, to_host=True)),
                           ("cpu", lambda: ej.decode(data, gpu=False, to_host=True))):
            f = judge(name, call, data, overflow)
            if f:
                found.append(f)
        try:
            out = ej.decode_batch([data, good], to_host=True)
            if not same(out[1], good_ref):
                found.append("batch: the known-good neighbour decoded wrongly")
            f = judge("batch", lambda: out[0], data, overflow)
            if f:
                found.append(f)
        except ej.DecodeError as e:
            if not str(e).startswith("file 0 of the list"):
                found.append(f"batch: error naming another file: {str(e)[:120]}")
            elif overflow:
                if "refused" not in str(e):
                    found.append(f"batch: an error other than the refusal ({str(e)[:120]})")
            else:
                f = refused("batch", str(e), data)
                if f:
                    found.append(f)
        except Exception:                                   # noqa: BLE001
            found.append("batch: " + traceback.format_exc()[-400:])
        if overflow:
            rec["openjpeg"] = "would overflow (not run)"
        else:
            r1 = ref_at(data, 1)
            rec["openjpeg"] = "fails" if isinstance(r1, Exception) else "decodes"
        rec["status"] = "FINDING" if found else "ok"
        if found:
            rec["findings"] = found
        conn.send(("done", idx, rec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--src", default=SRC, help="the library's src folder (default: this tree's)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        os.remove(a.out)
    ctx = mp.get_context("spawn")

    def start():
        pc, cc = ctx.Pipe()
        p = ctx.Process(target=worker, args=(cc, a.src, a.seeds, a.seed), daemon=True)
        p.start()
        if not pc.poll(900):
            p.kill()
            raise SystemExit("a worker was not ready within 900 s")
        pc.recv()
        return {"p": p, "c": pc, "case": None, "since": 0, "stage": None}

    ws = [start() for _ in range(a.workers)]
    todo = list(range(a.cases))
    results, findings, counts = {}, [], {}
    t0 = last = time.time()
    while todo or any(w["case"] is not None for w in ws):
        for k, w in enumerate(ws):
            if w["case"] is None and todo:
                w["case"], w["since"], w["stage"] = todo.pop(0), time.time(), "sent"
                w["c"].send(w["case"])
            if w["case"] is None:
                continue
            dead = not w["p"].is_alive()
            try:
                ready = w["c"].poll(0.01)
            except (EOFError, OSError):                     # (a worker that died: the pipe has ended)
                ready, dead = False, True
            if ready:
                try:
                    kind, idx, payload = w["c"].recv()
                except EOFError:
                    dead = True
                else:
                    if kind == "stage":
                        w["stage"] = payload
                        continue
                    results[idx] = payload
                    st = payload["status"]
                    counts[st] = counts.get(st, 0) + 1
                    k2 = "openjpeg " + payload.get("openjpeg", "?")
                    counts[k2] = counts.get(k2, 0) + 1
                    if st == "FINDING":
                        findings.append(payload)
                    w["case"] = None
                    continue
            if dead or time.time() - w["since"] > a.timeout:
                rec = {"case": w["case"], "status": "WORKER-DIED" if dead else "HANG", "stage": w["stage"]}
                results[w["case"]] = rec
                findings.append(rec)
                counts[rec["status"]] = counts.get(rec["status"], 0) + 1
                try:
                    w["p"].kill()
                except Exception:                           # noqa: BLE001
                    pass
                ws[k] = start()
        if time.time() - last > 15:
            last = time.time()
            print(f"{len(results)}/{a.cases} cases, {time.time() - t0:.0f} s: {counts}", flush=True)
    for w in ws:
        try:
            w["c"].send(None)
        except Exception:                                   # noqa: BLE001
            pass
    judged = sum(1 for r in results.values() if r.get("status") != "skipped")
    summary = {"cases": a.cases, "done": len(results), "judged": judged, "seed": a.seed, "counts": counts,
               "seconds": round(time.time() - t0, 1), "findings": findings}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "findings"}))
    print(f"findings: {len(findings)}")
    for f in findings:
        print(" ", json.dumps(f)[:600])
    return 1 if findings or len(results) != a.cases else 0


if __name__ == "__main__":
    sys.exit(main())
