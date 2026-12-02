"""The native helper's per-code-block sizes and Tier-1 order against the numpy expressions they replace (step 13), on
random inputs of the shapes and ranges a decode gives them. Needs the native helper (ej2k_t2); no GPU.

Runs as a script (pytest collects it too: `python -m pytest tests`)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from exact_gpu_jpeg2000 import _native     # noqa: E402


def _need():
    assert _native.load() is not None, "native helper (ej2k_t2) not found or of another ABI"


def test_cb_sizes_match_numpy():
    _need()
    rng = np.random.default_rng(13)
    for ncb, segcap in ((1, 2), (7, 2), (1000, 2), (2048, 11), (210454, 2)):
        nsegs = rng.integers(0, segcap + 2, ncb).astype(np.int32)       # some past segcap: those must not count
        seg_len = rng.integers(0, 70000, ncb * segcap).astype(np.uint32)
        seg_passes = rng.integers(0, 40, ncb * segcap).astype(np.int32)
        cbb, dst, passes, total = _native.cb_sizes(ncb, segcap, nsegs, seg_len, seg_passes)
        live = np.arange(segcap)[None, :] < nsegs[:, None]
        want = np.where(live, seg_len.reshape(ncb, segcap).astype(np.int64) + 2, 0).sum(axis=1)
        assert np.array_equal(cbb, want), (ncb, segcap)
        assert np.array_equal(dst, np.concatenate([[0], np.cumsum(want)[:-1]])), (ncb, segcap)
        assert np.array_equal(passes, np.where(live, seg_passes.reshape(ncb, segcap), 0).sum(axis=1)), (ncb, segcap)
        assert total == int(want.sum())


def test_t1_order_matches_lexsort():
    _need()
    rng = np.random.default_rng(31)
    for ncb in (1, 2, 5, 333, 4096, 210454):
        for wide in (False, True):
            hi = 1025 if wide else 65
            w = rng.integers(1, hi, ncb).astype(np.int32)
            h = rng.integers(1, hi, ncb).astype(np.int32)
            nbps = rng.integers(0, 39, ncb).astype(np.uint32)
            passes = rng.integers(0, 120, ncb).astype(np.int64)
            got = _native.t1_order(w, h, nbps, passes)
            want = np.lexsort(np.stack((h.astype(np.int64), w.astype(np.int64), nbps.astype(np.int64), -passes)))
            assert got is not None and got.dtype == np.int32 and np.array_equal(got, want), (ncb, wide)
    # many ties: every key equal, the order is the index order
    z = np.zeros(1000, np.int32)
    assert np.array_equal(_native.t1_order(z, z, z.astype(np.uint32), z.astype(np.int64)), np.arange(1000))


if __name__ == "__main__":
    import traceback
    failed = []
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("ok", name, flush=True)
            except Exception:                       # noqa: BLE001
                failed.append(name)
                print("FAILED", name, flush=True)
                traceback.print_exc()
    if failed:
        print("failed:", ", ".join(failed))
        sys.exit(1)
