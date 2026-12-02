"""Which files nvJPEG2000 decodes: for each, the codestream's optional markers (SOP, EPH, PLT, TLM, as this library's
parser reads them) and nvJPEG2000's result (decoded, or the status its decode call returned). Run in its own process.

python bench/nvj_markers.py --out <json> <file> [...]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("EJ2K_PKG") or os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import cupy as cp                                          # noqa: E402,F401  (loads the CUDA runtime first)
import nvjpeg2k                                            # noqa: E402
from exact_gpu_jpeg2000 import _codestream as csp          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    h = nvjpeg2k.NvJpeg2k()
    res = dict(nvjpeg2k_version=h.version(), files=[])
    for p in a.files:
        data = open(p, "rb").read()
        _, cs = csp.parse(data)
        r = dict(file=os.path.relpath(p, os.path.dirname(os.path.dirname(p))).replace("\\", "/"),
                 sop=bool(cs.main.sop), eph=bool(cs.main.eph), plt="PLT" in cs.markers, tlm="TLM" in cs.markers)
        try:
            out = h.decode(data)
            r["nvjpeg2k"] = "decoded"
            del out
        except RuntimeError as e:
            r["nvjpeg2k"] = str(e)
        res["files"].append(r)
        print(json.dumps(r), flush=True)
    h.close()
    by = {}
    for r in res["files"]:
        key = ("SOP+EPH" if r["sop"] and r["eph"] else "SOP" if r["sop"] else "EPH" if r["eph"] else "neither")
        by.setdefault(key, {}).setdefault(r["nvjpeg2k"], 0)
        by[key][r["nvjpeg2k"]] += 1
    res["summary"] = by
    print(json.dumps(by), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
