"""The table of the DICOM WG04 samples ("public samples, licence not stated"): every file with this library's and
nvJPEG2000's time and which is faster, from a release's bench.json. Written between the markers
<!-- wg04-table:start --> and <!-- wg04-table:end --> of the given Markdown files.

python tools/wg04_table.py <release folder under bench/results> <file.md> [...]      (rewrite in place)
python tools/wg04_table.py <release folder> --check <file.md> [...]                  (exit 1 if a table differs)
"""
import json
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
G, A, N = "exact-gpu-jpeg2000", "exact-gpu-jpeg2000, decode()", "nvJPEG2000"
ROUTE = {"gpu": "GPU", "cpu": "CPU", "cpu1": "CPU, 1 thread"}
START, END = "<!-- wg04-table:start -->", "<!-- wg04-table:end -->"


def table(release):
    fs = json.load(open(os.path.join(ROOT, "bench", "results", release, "bench.json")))["files"]
    rows = [f for f in fs if f["set"] in ("medical", "medical-lossy")]
    rows.sort(key=lambda f: (f["file"][:3], f["set"] == "medical-lossy", f["file"]))
    won = sum(f["decoders"][A]["ms"] < f["decoders"][N]["ms"] for f in rows)
    same = sum(f["decoders"][A].get("identical") is True for f in rows)
    out = [START, "",
           f"DICOM WG04 compression samples: public samples, licence not stated (`docs/DATASETS.md`). Release "
           f"`{release}`: {same} of {len(rows)} identical to OpenJPEG; this library, as `decode()` is called, faster "
           f"than nvJPEG2000 on {won} of {len(rows)}. Times in ms, one image at a time; the route `decode()` took, and "
           f"the GPU route forced for reference.", "",
           "| file | coding | MP | decode() | route | GPU route | nvJPEG2000 | faster |", "|---|---|---|---|---|---|---|---|"]
    for f in rows:
        d = f["decoders"]
        a, g, n = d[A]["ms"], d[G]["ms"], d[N]["ms"]
        out.append(f"| {f['file'].split('.')[0]} | {'lossless' if f['set'] == 'medical' else 'lossy'} | "
                   f"{f.get('mp', 0):.2f} | {a:.1f} | {ROUTE.get(d[A].get('route'), '?')} | {g:.1f} | {n:.1f} | "
                   f"{'this library' if a < n else 'nvJPEG2000'} |")
    out += ["", END]
    return "\n".join(out)


def main():
    a = sys.argv[1:]
    release, check = a[0], "--check" in a
    files = [x for x in a[1:] if x != "--check"]
    t = table(release)
    bad = 0
    for p in files:
        s = open(p, encoding="utf-8").read()
        m = re.search(re.escape(START) + r".*?" + re.escape(END), s, re.S)
        if not m:
            print(f"{p}: no wg04-table markers")
            bad += 1
            continue
        if check:
            if m.group(0) != t:
                print(f"{p}: WG04 table differs from {release}")
                bad += 1
        else:
            open(p, "w", encoding="utf-8", newline="").write(s[:m.start()] + t + s[m.end():])
            print(f"{p}: WG04 table written from {release}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
