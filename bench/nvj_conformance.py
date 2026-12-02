"""nvJPEG2000 and this library on the lossy (9/7) files of OpenJPEG's conformance set, against OpenJPEG 2.5.4.

python bench/nvj_conformance.py --survey <survey json> --out <json>
For every conformance file whose coding uses the irreversible 9/7 in at least one tile component (from the survey's
features) and which OpenJPEG decodes: nvJPEG2000's samples (or its error) and this library's GPU route (or its
decline), each compared with OpenJPEG's samples: identical, or the number of differing samples and the largest
difference.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import numpy as np                                     # noqa: E402
import corpus                                          # noqa: E402
import nvjpeg2k                                        # noqa: E402
from exact_gpu_jpeg2000 import _decoder, _openjpeg, _codestream as csp   # noqa: E402


def cmp(comps, ref):
    if len(comps) != len(ref):
        return {"identical": False, "why": "component count"}
    nd, mx = 0, 0
    for c, r in zip(comps, ref):
        c = c.get() if hasattr(c, "get") else np.asarray(c)
        if c.shape != r.shape:
            return {"identical": False, "why": f"shape {c.shape} vs {r.shape}"}
        d = np.abs(c.astype(np.int64) - r.astype(np.int64))
        nd += int((d != 0).sum())
        mx = max(mx, int(d.max()))
    return {"identical": nd == 0, "differing_samples": nd, "max_diff": mx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--survey", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sv = {r["file"]: r for r in json.load(open(a.survey))["files"]}
    nvj = nvjpeg2k.NvJpeg2k()
    res = []
    for setname, p in corpus.files(["conformance"]):
        rel = os.path.relpath(p, corpus.ROOT).replace("\\", "/")
        r = sv.get(rel, {})
        feat = r.get("features", {})
        if not r.get("ok") or 0 not in feat.get("transform", []):
            continue
        data = open(p, "rb").read()
        ref = _openjpeg.decode(data)
        rec = {"file": os.path.basename(p), "prec": feat.get("prec"), "ncomp": feat.get("ncomp")}
        try:
            rec["nvjpeg2000"] = cmp(nvj.decode(data), ref.comps)
        except Exception as e:                         # noqa: BLE001
            rec["nvjpeg2000"] = {"error": str(e)[:160]}
        try:
            rec["exact-gpu-jpeg2000"] = cmp(_decoder.decode_gpu(data).components, ref.comps)
        except (csp.Unsupported, csp.CodestreamError, _decoder.GpuDeclined) as e:
            rec["exact-gpu-jpeg2000"] = {"declined": str(e)[:160]}
        res.append(rec)
        print(rec, flush=True)
    summ = {}
    for k in ("nvjpeg2000", "exact-gpu-jpeg2000"):
        v = [x[k] for x in res]
        summ[k] = dict(files=len(v), identical=sum(1 for x in v if x.get("identical")),
                       different=sum(1 for x in v if x.get("identical") is False),
                       errors_or_declined=sum(1 for x in v if "error" in x or "declined" in x),
                       max_diff=max((x.get("max_diff", 0) for x in v), default=0))
    print(json.dumps(summ, indent=1))
    json.dump({"summary": summ, "files": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
