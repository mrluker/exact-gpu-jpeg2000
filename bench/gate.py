"""Identity gate: decode every corpus file on the GPU and compare with OpenJPEG's samples.

python bench/gate.py --ref <survey json> --out <json> [--sets a,b] [--files substr] [--batch N]
                    [--t1 shared|global] [--expect <earlier gate json>] [--to-host]

A file counts as: "identical" (GPU decoded it; the image box, every component's size, offset, subsampling,
precision and signedness, and every sample equal to OpenJPEG's), "declined" (the GPU path declined it with a
reason; decode() then returns OpenJPEG's own result), or "DIFFERENT" / "CRASH" / "GPU-decoded-but-OpenJPEG-failed"
(failures). The reference hashes come from the survey JSON (bench/refhash.py, the same hashing); a file the survey
does not have is decoded by OpenJPEG on the spot. --t1 forces one Tier-1 kernel for every file. --expect fails the
gate when a file that was identical in the earlier run is not identical now, or is missing. The run's conditions
(OpenJPEG build, Tier-2 route, commit) are recorded in the output.
"""
import argparse
import collections
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import corpus                                                              # noqa: E402
import refhash                                                             # noqa: E402
from exact_gpu_jpeg2000 import _decoder, _openjpeg, _codestream as csp   # noqa: E402

T1_ROUTE = None
TO_HOST = False


def gpu_hash(img):
    if TO_HOST:                         # through decode(to_host=True)'s copy (page-locked arrays from the pool)
        return refhash.image_hash((img.x0, img.y0, img.x1, img.y1), _decoder.to_host(img.components), img.info)
    return refhash.gpu_hash(img)


def conditions():
    import subprocess
    try:
        commit = subprocess.run(["git", "-c", f"safe.directory={os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))}",
                                 "-C", os.path.join(os.path.dirname(__file__), ".."), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-c", f"safe.directory={os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))}",
                                "-C", os.path.join(os.path.dirname(__file__), ".."), "status", "--porcelain", "src"],
                               capture_output=True, text=True).stdout.strip()
    except OSError:
        commit, dirty = "?", ""
    return dict(openjpeg=_openjpeg.version(), openjpeg_path=_openjpeg.library_path(), tier2=_decoder.tier2_route(),
                t1_route=T1_ROUTE or "by passes", to_host=TO_HOST, host_copies=_decoder.pinned_report(), commit=commit, src_modified=bool(dirty), hash=refhash.VERSION,
                date=time.strftime("%Y-%m-%d %H:%M"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="")
    ap.add_argument("--files", default="")
    ap.add_argument("--batch", type=int, default=0,
                    help="decode files in groups of this size with decode_gpu_batch (0: one at a time)")
    ap.add_argument("--t1", choices=["shared", "shared_opj", "wpb", "wpb8", "global"], default=None)
    ap.add_argument("--expect", default="")
    ap.add_argument("--to-host", action="store_true", help="copy results to the host as decode(to_host=True) and "
                    "decode_batch(to_host=True) do")
    a = ap.parse_args()
    global T1_ROUTE, TO_HOST
    T1_ROUTE, TO_HOST = a.t1, a.to_host
    if a.t1 and a.batch:
        ap.error("--t1 applies to one-at-a-time decodes")
    ref = {r["file"]: r for r in json.load(open(a.ref))["files"] if r.get("hash", refhash.VERSION) == refhash.VERSION}
    sets = [s for s in a.sets.split(",") if s]
    res = []
    counts = collections.Counter()
    reasons = collections.Counter()
    allf = [(sn, p) for sn, p in corpus.files(sets)
            if not a.files or a.files in os.path.relpath(p, corpus.ROOT).replace("\\", "/")]
    step = max(1, a.batch)
    for k in range(0, len(allf), step):
        grp = allf[k:k + step]
        datas = [open(p, "rb").read() for _, p in grp]
        if a.batch:                     # one GPU pass for the group; its outputs are compared, then released
            try:
                outs = _decoder.decode_gpu_batch(datas, host=TO_HOST)
            except Exception:                     # noqa: BLE001
                outs = [RuntimeError(traceback.format_exc()[-600:])] * len(grp)
        else:
            outs = [None] * len(grp)
        for (setname, p), data, o in zip(grp, datas, outs):
            rel = os.path.relpath(p, corpus.ROOT).replace("\\", "/")
            rec = check(setname, rel, data, o, a.batch, ref.get(rel), reasons)
            counts[(setname, rec["status"])] += 1
            res.append(rec)
            print(f"{setname:13s} {rel[-48:]:48s} {rec['status']:10s} {rec.get('reason', '')[:90]}", flush=True)
        del outs
    summary = {f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())}
    regressions = []
    if a.expect:
        now = {r["file"]: r["status"] for r in res}
        for r in json.load(open(a.expect))["files"]:
            if r["status"] == "identical" and now.get(r["file"]) != "identical":
                regressions.append((r["file"], now.get(r["file"], "MISSING")))
        for f, st in regressions:
            print("REGRESSION", f, st)
    json.dump({"conditions": conditions(), "summary": summary, "reasons": reasons.most_common(),
               "regressions": regressions, "files": res}, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    bad = sum(v for (s, st), v in counts.items() if st in ("DIFFERENT", "CRASH", "GPU-decoded-but-OpenJPEG-failed"))
    print(f"{len(res)} files; {bad} failures; {len(regressions)} regressions against {a.expect or '-'}")
    return 1 if bad or regressions or not res else 0


def check(setname, rel, data, o, batch, r, reasons):
    rec = {"set": setname, "file": rel}
    t0 = time.perf_counter()
    if True:
        try:
            if batch:
                if isinstance(o, Exception):
                    raise o
                img = o
            else:
                img = _decoder.decode_gpu(data, t1_route=T1_ROUTE)
            hsh = gpu_hash(img)
            rec["seconds"] = time.perf_counter() - t0
            if r is None:                       # no stored reference: decode with OpenJPEG now
                try:
                    refimg = _openjpeg.decode(data)
                    r = {"ok": True, "sha256": refhash.ref_hash(refimg)}
                except _openjpeg.OpenJPEGError:
                    r = {"ok": False}
            if not r.get("ok"):
                rec["status"] = "GPU-decoded-but-OpenJPEG-failed"
            elif hsh == r["sha256"]:
                rec["status"] = "identical"
            else:
                rec["status"] = "DIFFERENT"
        except (csp.Unsupported, csp.CodestreamError, _decoder.GpuDeclined) as e:
            rec["status"] = "declined"
            rec["reason"] = f"{type(e).__name__}: {e}"
            reasons[rec["reason"][:110]] += 1
        except Exception:                         # noqa: BLE001
            rec["status"] = "CRASH"
            rec["reason"] = traceback.format_exc()[-600:]
    return rec


if __name__ == "__main__":
    sys.exit(main())
