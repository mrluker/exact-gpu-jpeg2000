"""The arithmetic check (src/exact_gpu_jpeg2000/_arith.py): OpenJPEG's float operations on the GPU against NumPy
float32, bit for bit, on 65,536 cases. It must pass with the library's NVRTC options and fail when the options
change the arithmetic (each negative build fails on its own canary operations), its verdict is cached per
toolchain, and a failed check sends 9/7 files to OpenJPEG while 5/3 files stay on the GPU. Runs as a script (pytest
collects it too: `python -m pytest tests`); needs a GPU.
"""
import base64
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def _opts(old, new):
    from exact_gpu_jpeg2000 import _arith
    assert old in _arith.NVRTC_OPTIONS, old
    return tuple(new if o == old else o for o in _arith.NVRTC_OPTIONS)


def test_check_passes_with_the_library_options():
    from exact_gpu_jpeg2000 import _arith
    r = _arith.run()
    assert r["passed"] and r["cases"] == 65536 and r["mismatches"] == 0, r


def test_contraction_fails_the_check():
    from exact_gpu_jpeg2000 import _arith
    r = _arith.run(_opts("--fmad=false", "--fmad=true"))
    assert not r["passed"], r
    assert set(r["by_operation"]) == {"plain_madd", "plain_mul_sub"}, r["by_operation"]


def test_flush_to_zero_fails_the_check():
    from exact_gpu_jpeg2000 import _arith
    r = _arith.run(_opts("--ftz=false", "--ftz=true"))
    assert not r["passed"], r
    assert set(r["by_operation"]) == {"sub_mul", "sub_add"}, r["by_operation"]


def test_approximate_division_fails_the_check():
    from exact_gpu_jpeg2000 import _arith
    r = _arith.run(_opts("--prec-div=true", "--prec-div=false"))
    assert not r["passed"], r
    assert set(r["by_operation"]) == {"plain_div"}, r["by_operation"]


def test_cupy_rawmodule_would_flush_subnormals():
    """Why the library compiles through _arith.compile_module: CuPy's RawModule appends -ftz=true, so the same kernel
    built there flushes a subnormal sum to zero, while the library's build keeps it (as OpenJPEG does)."""
    import cupy as cp
    from exact_gpu_jpeg2000 import _arith
    src = r'''extern "C" __global__ void k(const float *a, float *o) { o[0] = __fadd_rn(a[0], a[0]); }'''
    x = cp.asarray(np.array([1e-40], np.float32))
    want = (np.array([1e-40], np.float32) + np.array([1e-40], np.float32)).view(np.uint32)[0]
    o = cp.zeros(1, cp.float32)
    _arith.compile_module(src).get_function("k")((1,), (1,), (x, o))
    assert o.get().view(np.uint32)[0] == want != 0
    o[:] = 0
    cp.RawModule(code=src, options=_arith.NVRTC_OPTIONS).get_function("k")((1,), (1,), (x, o))
    assert o.get().view(np.uint32)[0] == 0          # if CuPy ever stops forcing ftz, this documents the change


def test_verdict_is_cached_per_toolchain():
    from exact_gpu_jpeg2000 import _arith
    old = os.environ.get("EJ2K_SETTINGS_DIR")
    with tempfile.TemporaryDirectory() as d:
        os.environ["EJ2K_SETTINGS_DIR"] = d
        try:
            first = _arith.cached()
            second = _arith.cached()
        finally:
            if old is None:
                os.environ.pop("EJ2K_SETTINGS_DIR")
            else:
                os.environ["EJ2K_SETTINGS_DIR"] = old
    assert first["passed"] and not first["from_cache"] and second["from_cache"], (first, second)
    k = first["key"]
    assert set(k) == {"driver", "nvrtc", "compute_capability", "options", "check_sha256"}, k
    assert _arith.key(_opts("--ftz=false", "--ftz=true")) != k     # other options: another key, checked again


def test_failed_check_sends_97_to_openjpeg_and_keeps_53_on_the_gpu():
    import exact_gpu_jpeg2000 as ej2k
    from exact_gpu_jpeg2000 import _decoder, _selfcheck_data
    ej2k.self_check()                                # the check has run (ARITH_OK set) before the patch
    cases = {name: base64.b64decode(b64) for name, _n, _sha, b64 in _selfcheck_data.CASES}
    lossy, lossless = cases["rgb8_lossy_97_ict"], cases["gray16_layers"]
    real = _decoder.ARITH_OK
    try:
        _decoder.ARITH_OK = False
        a = ej2k.decode(lossy, cpu_below=0)
        b = ej2k.decode(lossless, cpu_below=0)
    finally:
        _decoder.ARITH_OK = real
    assert a.path == "cpu" and "arithmetic check" in (a.reason or ""), (a.path, a.reason)
    assert b.path == "gpu", (b.path, b.reason)
    c = ej2k.decode(lossy, cpu_below=0)
    assert c.path == "gpu", (c.path, c.reason)
    # the same samples on either route: OpenJPEG's (CPU) and the GPU's after the check passed again
    import numpy as np
    ga = [x.get() if hasattr(x, "get") else np.asarray(x) for x in a.components]
    gc = [x.get() if hasattr(x, "get") else np.asarray(x) for x in c.components]
    assert len(ga) == len(gc) and all(np.array_equal(x, y) for x, y in zip(ga, gc))
    assert ej2k.device_report()["arithmetic_check"]["passed"]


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
