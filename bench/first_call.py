"""What a cold start costs: the first decode in a fresh process (kernel compile, or load from CuPy's cache, plus
the self-check), the first decode of a file with a new layout, and the same file again (warm).

python bench/first_call.py --out <json> <file> [<file> ...]
Each file is measured in its own fresh process, GPU route (cpu_below=0). Files read before timing.
"""
import argparse
import json
import os
import subprocess
import sys

CHILD = r'''
import os, sys, time, json
sys.path.insert(0, {src!r})
os.environ["EJ2K_NO_MEASURE"] = "1"
t0 = time.perf_counter()
import cupy as cp
import exact_gpu_jpeg2000 as ej2k
t_import = time.perf_counter() - t0
paths = {paths!r}
datas = [open(p, "rb").read() for p in paths]
def run(d):
    t = time.perf_counter(); img = ej2k.decode(d, cpu_below=0); cp.cuda.Device().synchronize()
    return time.perf_counter() - t, img.path
first, p1 = run(datas[0])              # compile or cache load, self-check, new layout
new_layout, p2 = run(datas[1])         # another layout
again = sorted(run(datas[1])[0] for _ in range(5))[2]
print(json.dumps(dict(import_s=t_import, first_call_s=first, new_layout_s=new_layout, warm_s=again,
                      paths=[p1, p2])))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
    res = []
    for f in a.files:
        warmup = a.files[0] if f != a.files[0] else a.files[-1]
        code = CHILD.format(src=src, paths=[warmup, f])
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        r = json.loads(line[-1]) if line else {"error": p.stderr[-500:]}
        r["file"] = os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)
        res.append(r)
        print(json.dumps(r), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
