"""The vectorised geometry (build) must equal the per-band reference (build_slow).

Collected by pytest (`python -m pytest tests`): on the built-in self-check codestreams (host only: no GPU, no data). As a script
(python tests/test_geometry.py): on every file of the corpus (bench/corpus.py, docs/DATASETS.md), which the release
gates run."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
from exact_gpu_jpeg2000 import _codestream as csp, _geometry   # noqa: E402


def compare(cs):
    a, b = _geometry.build(cs), _geometry.build_slow(cs)
    assert a.out_size == b.out_size
    for part in ("tc", "res", "band", "prc", "cb"):
        da, db = getattr(a, part), getattr(b, part)
        assert set(da) == set(db), (part, set(da) ^ set(db))
        for k in db:
            assert np.array_equal(np.asarray(da[k]), np.asarray(db[k])), (part, k)
    assert a.steps == b.steps


def test_selfcheck_layouts():
    import base64
    from exact_gpu_jpeg2000 import _selfcheck_data
    n = 0
    for _name, _n, _sha, b64 in _selfcheck_data.CASES:
        _, cs = csp.parse(base64.b64decode(b64))
        compare(cs)
        n += 1
    assert n >= 5


def main():
    import corpus
    n = bad = 0
    ta = tb = 0.0
    for _, p in corpus.files():
        try:
            _, cs = csp.parse(open(p, "rb").read())
        except (csp.Unsupported, csp.CodestreamError):
            continue
        try:
            t0 = time.perf_counter(); _geometry.build(cs); t1 = time.perf_counter(); _geometry.build_slow(cs)
            t2 = time.perf_counter(); ta += t1 - t0; tb += t2 - t1
        except csp.Unsupported:
            continue
        n += 1
        try:
            compare(cs)
        except AssertionError as e:
            bad += 1
            print("DIFF", p, e)
    print(f"{n} files, {bad} different; vectorised {ta:.2f} s, reference {tb:.2f} s")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
