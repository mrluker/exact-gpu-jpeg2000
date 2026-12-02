"""Rewrite the local paths in result JSON files as paths relative to the data root, the downloads folder or the
repository, so a result file names its inputs without naming the machine they were measured on.

python tools/sanitize_results.py <json> [<json> ...]          (in place)
    --data <dir>       the data root used for the run ($EJ2K_DATA)
    --downloads <dir>  the downloads folder used for the run

Strings are rewritten when they start with one of the roots (either slash direction): data root -> "data/...",
downloads -> "downloads/...", the repository -> "" (relative). The OpenJPEG library path becomes "openjp2 (local
build)". Anything else that still looks like a drive path or user folder is reported, and the file is not written.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LOCAL = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|[\\/](?:Users|home)[\\/]", re.I)


def norm(p):
    return p.replace("\\", "/").rstrip("/") + "/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--data", default=os.environ.get("EJ2K_DATA", ""))
    ap.add_argument("--downloads", default=os.environ.get("EJ2K_DOWNLOADS", ""))
    a = ap.parse_args()
    roots = [(norm(a.data), "data/")] if a.data else []
    roots += [(norm(a.downloads), "downloads/")] if a.downloads else []
    roots.append((norm(ROOT), ""))

    def fix(v, left):
        if isinstance(v, str):
            s = v.replace("\\", "/") if LOCAL.search(v) else v
            for r, to in roots:
                if s.lower().startswith(r.lower()):
                    s = to + s[len(r):]
                    break
            if s.lower().endswith(("openjp2.dll", "libopenjp2.so", "libopenjp2.dylib")) and LOCAL.search(s):
                s = "openjp2 (local build)"
            if LOCAL.search(s):
                left.append(v)
            return s
        if isinstance(v, list):
            return [fix(x, left) for x in v]
        if isinstance(v, dict):
            return {fix(k, left) if isinstance(k, str) else k: fix(x, left) for k, x in v.items()}
        return v

    bad = 0
    for p in a.files:
        left = []
        d = fix(json.load(open(p, encoding="utf-8")), left)
        if left:
            bad += 1
            print(f"NOT WRITTEN {p}: {len(left)} local strings left, e.g. {left[0][:100]!r}")
            continue
        json.dump(d, open(p, "w", encoding="utf-8", newline=""), indent=1)
        print(f"ok {p}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
