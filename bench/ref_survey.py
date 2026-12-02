"""Decode every corpus file with one OpenJPEG build; record output hashes, times and (prof build) stage times.

python bench/ref_survey.py --lib <openjp2.dll> --out <json> [--sets a,b] [--threads N] [--repeat R]

Each file is decoded in this process. A file OpenJPEG rejects is recorded with its error. With the prof build
(exports opj_ej2k_prof), the per-stage wall times of the last repeat are recorded too.
"""
import argparse
import ctypes as C
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from exact_gpu_jpeg2000 import _openjpeg as ref, _codestream as csp   # noqa: E402
import corpus                                                         # noqa: E402
import refhash                                                        # noqa: E402

STAGES = ["t2", "t1", "dwt", "mct", "dc_shift"]


def features(data):
    try:
        jp, cs = csp.parse(data)
    except (csp.Unsupported, csp.CodestreamError) as e:
        return {"parse": f"{type(e).__name__}: {e}"}
    tcs = list(cs.tiles.values()) or [cs.main]
    comps = [c for t in tcs for c in t.comps]
    f = {
        "parse": "ok", "w": cs.xsiz - cs.x0, "h": cs.ysiz - cs.y0, "ncomp": cs.ncomp, "prec": sorted(set(cs.prec)),
        "sgnd": sorted(set(cs.sgnd)), "sub": sorted(set(zip(cs.dx, cs.dy))), "tiles": cs.ntiles_x * cs.ntiles_y,
        "tile_parts": len(cs.parts), "transform": sorted(set(c.transform for c in comps)),
        "mct": sorted(set(t.mct for t in tcs)), "layers": sorted(set(t.layers for t in tcs)),
        "prog": sorted(set(t.progression for t in tcs)), "numres": sorted(set(c.numres for c in comps)),
        "cblk": sorted(set((c.cblkw_exp, c.cblkh_exp) for c in comps)),
        "cblk_style": sorted(set(c.cblk_style for c in comps)),
        "precincts": any(c.precincts_defined for c in comps), "sop": any(t.sop for t in tcs),
        "eph": any(t.eph for t in tcs), "poc": any(t.poc for t in tcs),
        "roi": any(any(t.roishift) for t in tcs), "ppm": cs.has_ppm, "ppt": any(p.ppt for p in cs.parts),
        "qstyle": sorted(set(q.style for t in tcs for q in t.quants)),
        "eoc": cs.has_eoc, "markers": sorted(cs.markers),
    }
    if jp:
        f["jp2"] = {"pclr": jp.pclr, "cdef": jp.cdef is not None, "colr": [c[3] for c in jp.colr]}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--no-features", action="store_true")
    a = ap.parse_args()
    lib = ref.load(a.lib)
    try:
        prof = (C.c_double * 8).in_dll(lib, "opj_ej2k_prof")
    except ValueError:
        prof = None
    out = {"lib": a.lib, "version": ref.version(), "threads": a.threads, "repeat": a.repeat, "files": []}
    sets = [s for s in a.sets.split(",") if s]
    t_all = time.perf_counter()
    for setname, p in corpus.files(sets):
        with open(p, "rb") as fh:
            data = fh.read()
        rec = {"set": setname, "file": os.path.relpath(p, corpus.ROOT).replace("\\", "/"), "bytes": len(data)}
        if not a.no_features:
            rec["features"] = features(data)
        times = []
        try:
            for r in range(a.repeat):
                if prof is not None:
                    for i in range(8):
                        prof[i] = 0.0
                t0 = time.perf_counter()
                im = ref.decode(data, threads=a.threads)
                times.append(time.perf_counter() - t0)
            rec.update(ok=True, sha256=refhash.ref_hash(im), hash=refhash.VERSION, seconds=min(times), samples=int(sum(c.size for c in im.comps)),
                       pixels=int((im.x1 - im.x0) * (im.y1 - im.y0)), warnings=im.warnings[:5])
            if prof is not None:
                rec["stages"] = {k: prof[i] for i, k in enumerate(STAGES)}
        except Exception as e:      # noqa: BLE001 - the reference's own rejection is a result
            rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
        out["files"].append(rec)
        print(f"{rec['set']:13s} {rec['file'][-40:]:40s} {'ok' if rec['ok'] else 'ERR'} "
              f"{rec.get('seconds', 0) * 1e3:9.1f} ms", flush=True)
    out["total_seconds"] = time.perf_counter() - t_all
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
