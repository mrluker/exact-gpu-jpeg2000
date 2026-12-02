"""The public API on the built-in self-check codestreams: GPU route identical to the CPU route (OpenJPEG).

Runs as a script (pytest collects it too: `python -m pytest tests`). Needs a GPU and libopenjp2 (EJ2K_OPENJPEG).
"""
import base64
import os
import sys

import numpy as np

os.environ.setdefault("EJ2K_NO_MEASURE", "1")          # no background measurement during the tests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import exact_gpu_jpeg2000 as ej2k                     # noqa: E402
from exact_gpu_jpeg2000 import _decoder, _selfcheck_data     # noqa: E402


def cases():
    return [(name, base64.b64decode(b64)) for name, _n, _sha, b64 in _selfcheck_data.CASES]


def test_self_check_passes():
    rep = ej2k.self_check()
    assert rep["passed"], rep
    assert rep["cases"] == (len(_decoder.T1_ROUTES) + 1) * len(_selfcheck_data.CASES), rep   # each Tier-1 kernel, the batch
    assert any("lossy_97" in c[0] for c in _selfcheck_data.CASES)


def test_gpu_equals_cpu():
    for name, data in cases():
        g = ej2k.decode(data, cpu_below=0)              # these images are small: force the GPU route
        c = ej2k.decode_cpu(data)
        assert g.path == "gpu", (name, g.reason)
        assert c.path == "cpu"
        for a, b in zip(g.components, c.components):
            assert np.array_equal(a.get(), b), name


def test_small_image_routed_to_cpu_with_reason():
    name, data = cases()[0]
    img = ej2k.decode(data, cpu_below=10**9)
    assert img.path == "cpu" and "small image" in img.reason, img.reason
    ref = ej2k.decode_cpu(data)
    for a, b in zip(img.components, ref.components):
        assert np.array_equal(a.get(), b)


def test_auto_route_predicts_and_says_why():
    # with the routing examples (this machine's, or the development machine's), every route gives OpenJPEG's
    # samples and says why it was taken
    from exact_gpu_jpeg2000 import _route
    for name, data in cases():
        img = ej2k.decode(data)
        ref = ej2k.decode_cpu(data)
        assert img.path in ("gpu", "cpu"), name
        if img.path == "cpu":
            assert "predicted" in img.reason or "small image" in img.reason, img.reason
        for a, b in zip(img.components, ref.components):
            assert np.array_equal(a.get() if hasattr(a, "get") else a, b), name
    m, src = _route.models()
    assert m is not None and _route._valid(m), src


def test_batch_equals_cpu():
    datas = [d for _, d in cases()] * 3
    imgs = ej2k.decode(datas)
    assert len(imgs) == len(datas)
    for d, img in zip(datas, imgs):
        assert img.path == "gpu", img.reason
        ref = ej2k.decode_cpu(d)
        for a, b in zip(img.components, ref.components):
            assert np.array_equal(a.get(), b)


def test_output_types():
    # narrow by default (uint8 / int8 up to 8 bits, uint16 / int16 up to 16, int32 above), int32 on request, NumPy
    # with to_host; the same values on every route and type, equal to OpenJPEG's int32 samples
    want = {(False, 8): np.uint8, (True, 8): np.int8, (False, 16): np.uint16, (True, 16): np.int16}
    for name, data in cases():
        ref = ej2k.decode_cpu(data, dtype="int32")
        assert all(c.dtype == np.int32 for c in ref.components), name
        for kw in (dict(cpu_below=0), dict(gpu=False), dict(cpu_below=0, to_host=True), dict(gpu=False, to_host=True)):
            for dt in ("narrow", "int32"):
                img = ej2k.decode(data, dtype=dt, **kw)
                for a, b, inf in zip(img.components, ref.components, img.info):
                    assert isinstance(a, np.ndarray) == bool(kw.get("to_host")), (name, kw)
                    p = 8 if inf["prec"] <= 8 else 16 if inf["prec"] <= 16 else 32
                    t = np.int32 if dt == "int32" or p == 32 else want[(bool(inf["sgnd"]), p)]
                    assert a.dtype == t, (name, kw, dt, a.dtype, t)
                    assert np.array_equal(a.get() if hasattr(a, "get") else a, b), (name, kw, dt)
        for dt in ("narrow", "int32"):
            for img in ej2k.decode([data, data], dtype=dt, to_host=True):
                for a, b in zip(img.components, ref.components):
                    assert isinstance(a, np.ndarray) and np.array_equal(a, b), (name, dt)
    try:
        ej2k.decode(cases()[0][1], dtype="float32")
    except ValueError:
        return
    raise AssertionError("an unknown dtype must raise ValueError")


def test_gpu_off_gives_cpu_route():
    name, data = cases()[0]
    img = ej2k.decode(data, gpu=False)
    assert img.path == "cpu" and img.reason == "gpu=False"


def test_rejected_file_raises():
    try:
        ej2k.decode(b"\xff\x4f\xff\x51" + b"\x00" * 20)
    except ej2k.DecodeError:
        return
    raise AssertionError("a file OpenJPEG rejects must raise DecodeError")


def test_batch_names_rejected_file():
    good = cases()[0][1]
    try:
        ej2k.decode([good, b"\xff\x4f\xff\x51" + b"\x00" * 20, good])
    except ej2k.DecodeError as e:
        assert "file 1 of the list" in str(e), e
        return
    raise AssertionError("a list with a file OpenJPEG rejects must raise DecodeError")


def test_host_copies():
    # decode(to_host=True): page-locked arrays lent from the pool, the same values as .get(); a released block is kept
    # for reuse and lent again; above the live limit, or with EJ2K_PINNED=off, plain .get()
    import gc
    for n in list(range(1, 3 << 20, 77777)) + [1 << 20, (1 << 20) + 1, 48 << 20, 117 << 20, (1 << 30) + 5]:
        s = _decoder._pin_size(n)
        assert n <= s <= max(1 << 16, n + (n >> 2) + 0xFFFF), (n, s)
    name, data = cases()[0]
    dev = ej2k.decode(data, cpu_below=0)
    want = [c.get() for c in dev.components]
    gc.collect()
    live0 = _decoder.pinned_report()["live_mb"]
    img = ej2k.decode(data, cpu_below=0, to_host=True)
    assert img.path == "gpu", img.reason
    for a, b in zip(img.components, want):
        assert isinstance(a.base, _decoder._PinnedBlock) and a.flags.writeable and np.array_equal(a, b), name
    held = _decoder.pinned_report()
    assert held["live_mb"] > live0, held
    ptrs = {a.ctypes.data for a in img.components}
    del a, b                                                    # the loop's last array holds its block too
    img = None
    gc.collect()
    back = _decoder.pinned_report()
    assert back["live_mb"] == live0 and back["cached_mb"] > 0, back
    img = ej2k.decode(data, cpu_below=0, to_host=True)          # the same sizes: the released blocks again
    assert {a.ctypes.data for a in img.components} == ptrs
    img = None
    saved = _decoder.PIN_LIVE_MB, _decoder.PIN_MODE
    try:
        for live, mode in ((0, "auto"), (saved[0], "off")):
            _decoder.PIN_LIVE_MB, _decoder.PIN_MODE = live, mode
            f0 = _decoder.pinned_report()["fallbacks"]
            img = ej2k.decode(data, cpu_below=0, to_host=True)
            for a, b in zip(img.components, want):
                assert not isinstance(a.base, _decoder._PinnedBlock) and np.array_equal(a, b), (live, mode)
            f1 = _decoder.pinned_report()["fallbacks"]
            assert f1 - f0 == (len(want) if mode == "auto" else 0), (live, mode, f0, f1)
    finally:
        _decoder.PIN_LIVE_MB, _decoder.PIN_MODE = saved


def test_device_report():
    rep = ej2k.device_report()
    assert rep["gpu_path"] == "on", rep
    assert rep["openjpeg"] == "2.5.4" and rep["openjpeg_is_reference"], rep
    assert rep["tier2"] in ("native helper (CPU)", "GPU kernel") and rep["tier2_why"], rep
    assert set(rep["routes"]) >= {"pinned_cpu_below", "source", "examples", "rule"}, rep
    assert set(rep["host_copies"]) >= {"mode", "live_limit_mb", "cache_limit_mb", "fallbacks"}, rep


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
    print(ej2k.device_report())
    if failed:
        print("failed:", ", ".join(failed))
        sys.exit(1)
