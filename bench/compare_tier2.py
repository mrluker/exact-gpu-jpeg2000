"""Compare two gate runs file by file: the native (CPU) Tier-2 and the GPU Tier-2 (or any two gate modes that must
agree) must give the same result on every file: both identical to OpenJPEG, or both declined (with the same reason;
the amounts of memory a reason quotes, "7211 MB free", are left out of the comparison, since free memory differs
from one moment to the next).

python bench/compare_tier2.py <gate json, native> <gate json, gpu Tier-2>
"""
import json
import re
import sys


def reason(r):
    return re.sub(r"\d+ MB", "N MB", r.get("reason") or "")


def main():
    a = {r["file"]: r for r in json.load(open(sys.argv[1]))["files"]}
    b = {r["file"]: r for r in json.load(open(sys.argv[2]))["files"]}
    same = differ = 0
    for f in sorted(set(a) | set(b)):
        ra, rb = a.get(f), b.get(f)
        if ra is None or rb is None:
            print("MISSING", f)
            differ += 1
            continue
        ka = (ra["status"], reason(ra))
        kb = (rb["status"], reason(rb))
        if ka == kb and ra["status"] in ("identical", "declined"):
            same += 1
        else:
            differ += 1
            print("DIFFER", f, ka, kb)
    print(f"{same} files with the same result on both Tier-2 paths, {differ} different")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
