"""The 9/7 finish step's float-to-integer rule against OpenJPEG's (tcd.c opj_tcd_dc_level_shift_decode on x86-64):
v > (float)INT_MAX -> max; v < INT_MIN -> min; NaN -> min; else clamp(lrintf(v) + shift), round half to even;
exactly 2^31 is declined (MSVC's lrintf gives INT_MIN, glibc's gives 2^31: OpenJPEG's own result depends on the
platform). Calls the finish_all97 kernel on a crafted buffer. Runs as a script (pytest collects it too: `python -m pytest tests`); needs a GPU.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def run(values, prec=8, sgnd=False):
    import cupy as cp
    from exact_gpu_jpeg2000 import _decoder
    mod = _decoder._module()
    v = np.array(values, dtype=np.float32)
    n = len(v)
    buf = cp.asarray(v.view(np.int32))
    out = cp.zeros((1, n), dtype=cp.int32)
    dst = cp.asarray(np.array([out.data.ptr], dtype=np.uint64))
    i32 = lambda a: cp.asarray(np.array(a, dtype=np.int32))         # noqa: E731
    lo = -(1 << (prec - 1)) if sgnd else 0
    hi = (1 << (prec - 1)) - 1 if sgnd else (1 << prec) - 1
    shift = 0 if sgnd else 1 << (prec - 1)
    err = cp.zeros(1, dtype=cp.uint32)
    mod.get_function("finish_all97")(
        ((n + 255) // 256,), (256,),
        (buf, np.int64(n), np.int32(1), cp.asarray(np.array([0], np.int64)), i32([0]),      # one range: tc 0
         cp.asarray(np.array([0], np.int64)), i32([n]), i32([0]), i32([0]), i32([0]),
         i32([0]), i32([1]), i32([0]), i32([shift]), i32([lo]), i32([hi]), dst, i32([0]), i32([0]), i32([n]),
         i32([4]), err))
    return out.get()[0].tolist(), int(err.get()[0])


def test_rounding_and_ranges():
    vals = [0.5, 1.5, 2.5, -0.5, -1.5, 127.49, 127.5, -128.5, 1e9, -1e9, float("inf"), float("-inf"), float("nan"),
            2147483520.0, -2147483648.0]
    got, err = run(vals)
    # unsigned 8-bit: shift 128, clamp to [0, 255]; lrintf: half to even
    want = [128, 130, 130, 128, 126, 255, 255, 0, 255, 0, 255, 0, 0, 255, 0]
    assert got == want, (got, want)
    assert err == 0


def test_two_to_the_31_is_declined():
    _, err = run([2147483648.0])
    assert err & (1 << 13), err


if __name__ == "__main__":
    # every test runs; a failure prints its name and full traceback (not only the first one), exit code 1 at the end
    import traceback
    failed = []
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("ok", name, flush=True)
            except BaseException:                  # noqa: BLE001
                failed.append(name)
                print("FAILED", name, flush=True)
                traceback.print_exc()
    if failed:
        print("failed:", ", ".join(failed))
        sys.exit(1)
