"""Tiny and subnormal floats in the 9/7 path: values injected into a decode (_decoder._INJECT, a test-only hook) must
leave the samples as OpenJPEG's IEEE arithmetic gives them, subnormals kept (the library compiles with --ftz=false;
tests/test_arith.py checks the operations one by one).

- step sizes x 2^-100 before Tier-1: every coefficient then lies below 2^-60, every sample rounds to 0 and the
  result is the DC level shift alone (what OpenJPEG computes with such steps);
- 2^-100, 2^-130 and -2^-140 (the last two subnormal) written into every zero coefficient after Tier-1, before the
  wavelet, and added to every value after the wavelet, before the ICT and the rounding (few values are exactly zero
  there): too small to move any rounded sample, so the samples must equal OpenJPEG's own decode of the file. A large
  value injected the same way must change them (the hook is reached).

On the two lossy self-check codestreams (RGB with the ICT; 12-bit grey in tiles). Runs as a script (pytest collects
it too: `python -m pytest tests`); needs a GPU and libopenjp2 2.5.4.
"""
import base64
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

TINY = [2.0 ** -100, 2.0 ** -130, -(2.0 ** -140)]


def _cases():
    from exact_gpu_jpeg2000 import _selfcheck_data
    return {n: base64.b64decode(b) for n, _k, _s, b in _selfcheck_data.CASES if "_97" in n}


def _decode(data, inject):
    from exact_gpu_jpeg2000 import _decoder
    _decoder._INJECT = inject
    try:
        img = _decoder.decode_gpu(data, dtype="int32")
        return [c.get() for c in img.components], img.info
    finally:
        _decoder._INJECT = None


def _fill_zeros(value):
    """An injection that writes value into every zero of the 9/7 tile components (float bits in the int32 buffer)."""
    bits = int(np.array([value], np.float32).view(np.int32)[0])
    assert np.array([value], np.float32)[0] != 0

    def f(buf, g):
        import cupy as cp
        for k in np.flatnonzero(np.asarray(g.tc["transform"]) == 0):
            o = int(g.tc["offset"][k])
            n = int((g.tc["x1"][k] - g.tc["x0"][k]) * (g.tc["y1"][k] - g.tc["y0"][k]))
            v = buf[o:o + n]
            v[v == 0] = cp.int32(bits)
    return f


def _add(value):
    """An injection that adds value to every value of the 9/7 tile components (after the wavelet there are almost no
    exact zeros to fill; a tiny addition is absorbed by every value above about 2^-76 and stays as it is on zeros)."""
    v32 = np.float32(value)

    def f(buf, g):
        import cupy as cp
        for k in np.flatnonzero(np.asarray(g.tc["transform"]) == 0):
            o = int(g.tc["offset"][k])
            n = int((g.tc["x1"][k] - g.tc["x0"][k]) * (g.tc["y1"][k] - g.tc["y0"][k]))
            h = buf[o:o + n].get().view(np.float32) + v32   # on the host: CuPy's own kernels would flush subnormals
            buf[o:o + n] = cp.asarray(h.view(np.int32))
    return f


def test_tiny_step_sizes_give_the_dc_shift():
    for name, data in _cases().items():
        comps, info = _decode(data, {"halfstep": lambda h: h * np.float32(2.0 ** -100)})
        for c, inf in zip(comps, info):
            want = 0 if inf["sgnd"] else 1 << (inf["prec"] - 1)
            assert (c == want).all(), (name, np.unique(c)[:8], want)


def test_tiny_values_before_the_wavelet_and_before_the_ict():
    from exact_gpu_jpeg2000 import _openjpeg
    for name, data in _cases().items():
        ref = _openjpeg.decode(data).comps
        plain, _ = _decode(data, None)
        assert all((a == b).all() for a, b in zip(plain, ref)), name
        # before the wavelet: fill the (many) zero coefficients; before the ICT: add to every value (few are zero)
        inject = {"before_dwt": _fill_zeros, "before_finish": _add}
        for where, how in inject.items():                       # the hook is reached: a large value moves samples
            big, _ = _decode(data, {where: how(1000.0)})
            assert any((a != b).any() for a, b in zip(big, ref)), (name, where)
        for v in TINY:
            for where, how in inject.items():
                got, _ = _decode(data, {where: how(v)})
                assert all((a == b).all() for a, b in zip(got, ref)), (name, where, v)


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
