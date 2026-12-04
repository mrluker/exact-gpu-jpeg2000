"""exact-gpu-jpeg2000: JPEG 2000 decoding on NVIDIA GPUs with OpenJPEG's exact samples.

    import exact_gpu_jpeg2000 as ej2k
    img = ej2k.decode("scan.jp2")          # Image: .components (CuPy arrays: uint8 for 8-bit samples, uint16
                                             # up to 16 bits, int32 above; dtype="int32" for int32), .info, .path
    arr = img.to_array()                     # (H, W, C) when every component has the same size
    imgs = ej2k.decode(["a.jp2", "b.jp2"])   # a list: decoded together in one GPU pass

Every sample equals what OpenJPEG 2.5.4 (libopenjp2, the reference) decodes, lossless (5/3) and lossy (9/7).
A file the GPU path does not reproduce exactly is decoded by OpenJPEG itself and uploaded; one image that is
predicted to decode faster on the CPU (models measured per machine by configure(), see _route) is decoded by
OpenJPEG there. Decodes may overlap (several threads); one process uses one GPU (the first it decodes on).
``img.path`` says which route ran ("gpu" or "cpu") and ``img.reason`` why. A file OpenJPEG rejects raises
``DecodeError``.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

import numpy as np

from . import _codestream, _openjpeg, _tpindex
from ._codestream import CodestreamError, Unsupported

__version__ = "0.1.4"
__all__ = ["decode", "decode_batch", "decode_cpu", "Image", "DecodeError", "device_report", "self_check",
           "configure", "clear_caches"]


class DecodeError(RuntimeError):
    """OpenJPEG, the reference, rejects the file; so does this library."""


@dataclass
class Image:
    components: list            # per component: (h, w) array of its output type (comp_dtypes), CuPy on the GPU
                                # (both routes), NumPy with to_host=True
    info: list                  # per component: dx, dy, x0, y0, w, h, prec, sgnd
    path: str                   # "gpu" or "cpu"
    reason: str | None = None   # why the CPU route was taken
    warnings: list = field(default_factory=list)

    @property
    def on_gpu(self) -> bool:
        """True when the components are CuPy arrays in GPU memory (False: NumPy, with to_host=True or when the CPU
        route's upload was not possible; img.reason says why)."""
        return bool(self.components) and not isinstance(self.components[0], np.ndarray)

    def to_array(self):
        """Components stacked as (H, W, C), when they all have the same size."""
        shapes = {c.shape for c in self.components}
        if len(shapes) != 1:
            raise ValueError("components have different sizes (subsampled); use .components")
        if all(isinstance(c, np.ndarray) for c in self.components):
            return np.stack(self.components, axis=2)
        import cupy as cp
        return cp.stack(self.components, axis=2)


_gpu_state = {"checked": False, "ok": None, "why": None}
_state_lock = threading.Lock()


def _read(src):
    if isinstance(src, (bytes, bytearray, memoryview)):
        return bytes(src)
    with open(os.fspath(src), "rb") as f:
        return f.read()


def _refuse_overflow(data):
    """DecodeError for a file on which OpenJPEG 2.5.4 would write past the end of a heap buffer (_tpindex), on every
    route, before OpenJPEG or the GPU runs: OpenJPEG's result on it is undefined, and it can end the process."""
    why = _tpindex.openjpeg_overflow(data)
    if why:
        raise DecodeError(f"refused: {why}")


def _types(info, dtype):
    from ._decoder import comp_dtypes
    return comp_dtypes([i["prec"] for i in info], [i["sgnd"] for i in info], dtype)


def _narrow(c, t):
    """c (int32) as type t when every value fits (OpenJPEG clamps samples to the precision, so they do), else
    unchanged int32 rather than wrapped."""
    if c.size:
        info = np.iinfo(t)
        if int(c.min()) < info.min or int(c.max()) > info.max:
            return c
    return c.astype(t)


def decode_cpu(src, threads: int = 1, dtype: str = "narrow") -> Image:
    """OpenJPEG's own decode (the reference), as NumPy arrays: the same output types as decode() (dtype="int32":
    OpenJPEG's own int32)."""
    data = _read(src)
    _refuse_overflow(data)
    try:
        ref = _openjpeg.decode(data, threads=threads)
    except _openjpeg.OpenJPEGError as e:
        raise DecodeError(str(e)) from e
    comps = [c if c.dtype == t else _narrow(c, t) for c, t in zip(ref.comps, _types(ref.info, dtype))]
    return Image(comps, ref.info, "cpu", None, ref.warnings)


def _cpu_route(data, reason, threads=None, dtype="narrow", to_host=False):
    """OpenJPEG on all CPU threads (the same samples as on one thread), uploaded to the GPU when it can be (not
    with to_host=True); when CuPy is missing or the upload fails (no usable GPU, out of memory) the components stay
    NumPy arrays."""
    img = decode_cpu(data, threads=threads or os.cpu_count() or 1, dtype=dtype)
    if to_host:
        img.reason = reason
        return img
    no_gpu = _no_cuda_device()
    if no_gpu:                       # never start CUDA without a usable device (see _no_cuda_device)
        img.reason = f"{reason}; not uploaded to the GPU ({no_gpu}): NumPy arrays"
        return img
    try:
        import cupy as cp
        img.components = [cp.asarray(c) for c in img.components]
    except ImportError:
        pass
    except Exception as e:          # noqa: BLE001  (no device, a CUDA error, out of memory)
        reason = f"{reason}; not uploaded to the GPU ({type(e).__name__}): NumPy arrays"
        if _is_no_device(e):
            _gpu_state["no_device"] = f"{type(e).__name__}: {e}"
    img.reason = reason
    return img


def _cuda_hidden():
    """True when CUDA_VISIBLE_DEVICES hides every GPU: empty, or a first entry that is not a device (CUDA stops at
    the first invalid entry, so "-1" means none)."""
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    if v is None:
        return False
    first = v.split(",")[0].strip()
    return first == "" or first.startswith("-")


def _is_no_device(e):
    s = f"{type(e).__name__}: {e}"
    return "cudaErrorNoDevice" in s or "CUDA_ERROR_NO_DEVICE" in s or "no CUDA-capable device" in s


def _no_cuda_device():
    """Why there is no CUDA device to use, without starting CUDA, or None. A process that hides every GPU
    (CUDA_VISIBLE_DEVICES) never calls into CUDA: with NVIDIA's Windows driver 560.94, a CUDA start that fails for
    want of a visible device left a driver thread that crashed the process (access violation) whenever another
    process held most of the GPU's memory (a development probe, 2026-11-29). Once a CUDA call has reported no
    device, it is not tried again either."""
    if _cuda_hidden():
        return "CUDA_VISIBLE_DEVICES hides every GPU"
    return _gpu_state.get("no_device")


def _host(img, to_host):
    if to_host:
        img.components = _decoder.to_host(img.components)      # page-locked arrays from a pool, or .get()
    return img


def decode(src, *, gpu: bool = True, cpu_below: int | None = None, dtype: str = "narrow", to_host: bool = False):
    """Decode a .jp2 / .j2k file (a path or bytes), or a list of them (decoded together, see decode_batch).

    Output: dtype="narrow" (default) gives each component the narrowest type that holds its samples exactly
    (uint8 / int8 up to 8 bits, uint16 / int16 up to 16, int32 above); dtype="int32", OpenJPEG's int32. The
    arrays stay in GPU memory (CuPy) unless to_host=True (NumPy; the CPU route then skips the upload).

    One image: on the GPU when it reproduces OpenJPEG exactly, else by OpenJPEG. With cpu_below=None the route
    is the one predicted fastest for this image by the models measured on this machine (the GPU, OpenJPEG on all
    CPU threads, or OpenJPEG on one thread; device_report()["routes"]). cpu_below=<samples> (or EJ2K_CPU_BELOW)
    pins a plain threshold instead: fewer decoded samples (pixels x components) go to OpenJPEG on all CPU threads;
    0 always uses the GPU."""
    if isinstance(src, (list, tuple)):
        if cpu_below is not None:
            raise TypeError("cpu_below applies to one image; a list is decoded together (decode_batch)")
        return decode_batch(src, gpu=gpu, dtype=dtype, to_host=to_host)
    from ._decoder import comp_dtypes
    comp_dtypes([], [], dtype)                     # (checks the dtype argument)
    data = _read(src)
    _refuse_overflow(data)

    def cpu(reason, threads=None):
        return _cpu_route(data, reason, threads, dtype, to_host)
    if not gpu:
        return cpu("gpu=False")
    ok, why = _gpu_available()
    if not ok:
        return cpu(f"GPU path off: {why}")
    from . import _decoder, _route
    try:
        prep = _decoder.prepare(data)
    except (Unsupported, CodestreamError) as e:
        return cpu(str(e))
    except MemoryError:
        return cpu("out of host memory preparing the GPU decode")
    pin = (cpu_below, "cpu_below argument") if cpu_below is not None else _route.pinned()
    if pin is not None:
        thr, src_ = pin
        if prep.samples < thr:
            return cpu(f"small image: {prep.samples:,} samples, below cpu_below {thr:,} ({src_}); "
                       f"OpenJPEG on all CPU threads")
    else:
        route, threads, why = _route.choose(prep)
        _route.measure_in_background()
        if route == "cpu":
            return cpu(why, threads)
    why = None
    try:
        _decoder.check_budget(prep)
        g = _decoder.run(prep, _decoder._Marks(), None, dtype)[0]
        return _host(Image(g.components, g.info, "gpu"), to_host)
    except (Unsupported, CodestreamError, _decoder.GpuDeclined) as e:
        why = str(e)
    except Exception as e:          # noqa: BLE001
        if not (isinstance(e, MemoryError) or _decoder.is_gpu_error(e)):
            raise
        why = f"GPU error, decoded by OpenJPEG instead: {type(e).__name__}: {e}"
    prep = None                     # (outside the except block: the failed decode's buffers are released first)
    return cpu(why)


def decode_batch(srcs, *, gpu: bool = True, dtype: str = "narrow", to_host: bool = False) -> list:
    """Decode several files in one GPU pass (their code-blocks share the Tier-1 launch); a file the GPU path
    declines is decoded by OpenJPEG. Returns one Image per file, in order. A file OpenJPEG rejects raises
    DecodeError naming its position in the list (and an unreadable path raises OSError naming it). The results stay
    in GPU memory until the call returns, so on a small card a long list can leave too little room for its last
    files (they go to OpenJPEG); with to_host=True each result is copied out as soon as it is decoded."""
    from ._decoder import comp_dtypes
    comp_dtypes([], [], dtype)                     # (checks the dtype argument)
    datas = [_read(s_) for s_ in srcs]
    for i, d in enumerate(datas):
        try:
            _refuse_overflow(d)
        except DecodeError as e:
            raise DecodeError(f"file {i} of the list: {e}") from None

    def cpu(i, d, reason):
        try:
            return _cpu_route(d, reason, None, dtype, to_host)
        except DecodeError as e:
            raise DecodeError(f"file {i} of the list: {e}") from e
    if not gpu:
        return [cpu(i, d, "gpu=False") for i, d in enumerate(datas)]
    ok, why = _gpu_available()
    if not ok:
        return [cpu(i, d, f"GPU path off: {why}") for i, d in enumerate(datas)]
    from . import _decoder
    outs = _decoder.decode_gpu_batch(datas, dtype, host=to_host)       # (to_host: each result leaves GPU memory as it is done)
    res = []
    for i, (d, o) in enumerate(zip(datas, outs)):
        if isinstance(o, Exception):
            res.append(cpu(i, d, str(o)))
        else:
            res.append(_host(Image(o.components, o.info, "gpu"), to_host))
    return res


def clear_caches() -> None:
    """Release what the library keeps between calls: the cached layouts (host and GPU tables), this thread's
    page-locked gather buffer, the pooled page-locked host blocks no array holds, and CuPy's cached blocks."""
    from . import _decoder
    _decoder.clear_caches()


def configure(save: bool = True) -> dict:
    """Measure the routing models for one image now (about half a minute; needs Pillow) and keep them for this
    machine: the time of the GPU route and of OpenJPEG on all CPU threads and on one thread, on synthetic images."""
    from . import _route
    return _route.measure(save=save)


def _gpu_available():
    """Device check, then the self-check, once per process. Either failing turns the GPU path off (with one
    warning); decode() then returns OpenJPEG's own samples. One process uses one GPU: the tables and the self-check
    belong to the device of the first decode, and a decode with another current device goes to OpenJPEG."""
    with _state_lock:
        if _gpu_state["checked"]:
            if _gpu_state["ok"] and _gpu_state.get("device") is not None:
                import cupy as cp
                if cp.cuda.Device().id != _gpu_state["device"]:
                    return False, (f"one GPU per process: this process decodes on device {_gpu_state['device']}, "
                                   f"the current device is {cp.cuda.Device().id}")
            return _gpu_state["ok"], _gpu_state["why"]
        _gpu_state["checked"] = True
        no_gpu = _no_cuda_device()
        if no_gpu:                       # (no CUDA call at all: see _no_cuda_device)
            _gpu_state.update(ok=False, why=no_gpu)
            return False, no_gpu
        try:
            import cupy as cp
            dev = cp.cuda.Device()
            cc = dev.compute_capability
            if int(cc) < 50:
                raise RuntimeError(f"compute capability {cc} below 5.0")
        except Exception as e:      # noqa: BLE001
            _gpu_state.update(ok=False, why=f"{type(e).__name__}: {e}")
            if _is_no_device(e):
                _gpu_state["no_device"] = _gpu_state["why"]     # (the CPU route then skips its upload)
            return False, _gpu_state["why"]
        if os.environ.get("EJ2K_SELFCHECK", "1") != "0":
            from . import _arith, _decoder
            try:                                 # the float arithmetic, keyed on the toolchain (cached)
                arith = _arith.cached()
            except Exception as e:  # noqa: BLE001
                arith = {"passed": False, "cases": 0, "detail": f"arithmetic check raised {type(e).__name__}: {e}"}
            _gpu_state["arithmetic_check"] = arith
            _decoder.ARITH_OK = bool(arith.get("passed"))
            if not arith.get("passed") and not _gpu_state.get("arith_warned"):
                _gpu_state["arith_warned"] = True        # (once: the self-check may be retried after an out-of-memory)
                import warnings
                warnings.warn("exact_gpu_jpeg2000: 9/7 (lossy) files go to OpenJPEG: the arithmetic check failed "
                              "(device_report()['arithmetic_check'])", RuntimeWarning, stacklevel=3)
            try:
                rep = _run_self_check()
            except Exception as e:  # noqa: BLE001
                rep = {"passed": False, "cases": 0, "out_of_memory": False,
                       "detail": f"self-check raised {type(e).__name__}: {e}"}
            _gpu_state["self_check"] = rep
            if rep.get("out_of_memory"):            # not a fault of the GPU path: try again on the next call
                _gpu_state["checked"] = False
                return False, "out of GPU memory during the self-check (it runs again on the next call)"
            if not rep["passed"]:
                import warnings
                _gpu_state.update(ok=False, why="self-check failed: " + rep["detail"])
                warnings.warn("exact_gpu_jpeg2000: GPU path off, " + _gpu_state["why"], RuntimeWarning, stacklevel=3)
                return False, _gpu_state["why"]
        import cupy as cp
        _gpu_state.update(ok=True, why=None, device=cp.cuda.Device().id)
        return True, None


def _run_self_check() -> dict:
    """Decode the built-in codestreams on the GPU, lossless (5/3) and lossy (9/7), each through the three Tier-1
    kernels (shared memory, one code-block per warp, 32 per warp) and all together as one batch, with the Tier-2
    route in use. Every
    sample must equal OpenJPEG 2.5.4's (stored SHA-256)."""
    import base64
    import hashlib
    import time
    from . import _decoder, _selfcheck_data
    t0 = time.perf_counter()
    results = []
    oom = False

    def digest(img):
        h = hashlib.sha256()
        for c in img.components:
            h.update(c.get().astype("<i4").tobytes())
        return h.hexdigest()

    def attempt(name, fn, sha):
        nonlocal oom
        try:
            results.append((name, digest(fn()) == sha, None))
        except Exception as e:      # noqa: BLE001  (a CUDA error or a decline here means the GPU path is unusable)
            if "OutOfMemory" in type(e).__name__ or (isinstance(e, Unsupported) and "GPU memory" in str(e)):
                oom = True                       # not enough memory now: not a fault; checked again later
            results.append((name, False, f"{type(e).__name__}: {e}"))
    cases = [(name, sha, base64.b64decode(b64)) for name, _n, sha, b64 in _selfcheck_data.CASES
             if not (_decoder.ARITH_OK is False and "_97" in name)]     # 9/7 goes to OpenJPEG then
    for name, sha, data in cases:
        for route in _decoder.T1_ROUTES:
            attempt(f"{name} ({route}-memory Tier-1)", lambda: _decoder.decode_gpu(data, t1_route=route), sha)
    try:
        outs = _decoder.decode_gpu_batch([d for _, _, d in cases])
        for (name, sha, _), o in zip(cases, outs):
            attempt(f"{name} (batch)", lambda o=o: _raise(o) if isinstance(o, Exception) else o, sha)
    except Exception as e:          # noqa: BLE001
        if "OutOfMemory" in type(e).__name__:
            oom = True
        results.append(("batch", False, f"{type(e).__name__}: {e}"))
    bad = [r for r in results if not r[1]]
    return {"passed": not bad, "cases": len(results), "seconds": round(time.perf_counter() - t0, 3),
            "tier2": _decoder.tier2_route()[0], "out_of_memory": oom,
            "detail": "; ".join(f"{r[0]}: {r[2] or 'samples differ'}" for r in bad)}


def _raise(e):
    raise e


def self_check() -> dict:
    """Run the self-check now (it also runs once per process before the first GPU decode) and return its report.
    It follows the one-GPU rule: on a process whose GPU path is off, it returns the report that turned it off; with
    another device current than the one this process decodes on, it does not run."""
    with _state_lock:
        before = _gpu_state.get("self_check")
    ok, why = _gpu_available()                 # records this process's device (and runs the first check) if needed
    with _state_lock:
        dev = _gpu_state.get("device")
        stored = _gpu_state.get("self_check")
    if dev is None:
        return dict(stored) if stored else {"passed": False, "cases": 0, "out_of_memory": False,
                                            "detail": f"GPU path off: {why}"}
    if stored is not None and stored is not before:
        return dict(stored)                    # the check _gpu_available() has just run: not run twice
    import cupy as cp
    if cp.cuda.Device().id != dev:
        return {"passed": False, "cases": 0, "out_of_memory": False, "not_run": True,
                "detail": f"one GPU per process: this process decodes on device {dev}, the current device is "
                          f"{cp.cuda.Device().id}; not run"}
    rep = _run_self_check()
    with _state_lock:
        _gpu_state["self_check"] = rep
        if not rep["passed"] and not rep.get("out_of_memory"):
            _gpu_state.update(checked=True, ok=False, why="self-check failed: " + rep["detail"])
    return rep


def device_report() -> dict:
    """What the library found and chose on this machine."""
    rep = {"version": __version__}
    try:
        rep["openjpeg"] = _openjpeg.version()
        rep["openjpeg_path"] = _openjpeg.library_path()
        rep["openjpeg_is_reference"] = rep["openjpeg"] == _openjpeg.REFERENCE_VERSION
    except OSError as e:
        rep["openjpeg"] = f"not found: {e}"
    ok, why = _gpu_available()
    rep["gpu_path"] = "on" if ok else f"off: {why}"
    rep["self_check"] = _gpu_state.get("self_check")
    rep["arithmetic_check"] = _gpu_state.get("arithmetic_check")
    from . import _decoder, _native
    rep["tier2"], rep["tier2_why"] = _decoder.tier2_route()
    rep["tier2_threads"] = (f"up to {_native.T2_THREADS} for the tiles of a multi-tile image"
                            if _native.load() is not None else "-")
    rep["memory_budget"] = (f"{_decoder.BUDGET_FRACTION:.0%} of free GPU memory per decode (or batch group)"
                            + (f", acting as a card of {_decoder.GPU_MEMORY_MB} MB" if _decoder.GPU_MEMORY_MB else ""))
    from . import _route
    pin = _route.pinned()
    m, src_ = _route.models()
    rep["routes"] = {"pinned_cpu_below": pin[0] if pin else None,
                     "source": pin[1] if pin else src_,
                     "measuring": ("in the background (EJ2K_MEASURE=1)" if os.environ.get("EJ2K_MEASURE") == "1"
                                   else "only when configure() is called"),
                     "examples": ({k: len(m["points"][k]) for k in ("53", "97")} if m and not pin else None),
                     "rule": ("pinned threshold in samples" if pin else
                              "nearest measured examples: GPU, OpenJPEG on all threads or on one thread"),
                     "cpu_threads": os.cpu_count(),
                     "tier1_shared_memory_at_most_passes": _decoder.T1_SMEM_PASSES,
                     "tier1_openjpeg_pass_copies_at_most_code_blocks": {"lossless": _decoder.T1_SMEM_OPJ_MAX_CB,
                                                                        "lossy": _decoder.T1_SMEM_LOSSY_MAX_CB},
                     "tier1_one_block_per_warp_at_most": {
                         "lossless": (f"{_decoder.T1_WPB_MAX_PASSES['lossless']} passes and"
                                      f" {_decoder.T1_WPB_MAX_CB['lossless']} code-blocks"),
                         "lossy": f"{_decoder.T1_WPB_MAX_CB['lossy']} code-blocks"},
                     "tier1_eight_blocks_per_warp_at_most_passes": {**_decoder.T1_WPB8_MAX_PASSES,
                                                                    "lossy": "any"},
                     "batch_alone_at_code_blocks": (_decoder.BATCH_ALONE_CB or "never (every file merged)"),
                     "tier1_lossless_also": {
                         "one_block_per_warp": (f"{_decoder.T1_WPB_SPARSE_MAX_PASSES} passes and "
                                                f"{_decoder.T1_WPB_SPARSE_MAX_CB} code-blocks with any pass"),
                         "eight_blocks_per_warp": f"any passes up to {_decoder.T1_WPB8_LOSSLESS_MAX_CB} code-blocks"},
                     "tier1_above_that": {"lossless": "32 code-blocks per warp (global)",
                                          "lossy": "8 code-blocks per warp (wpb8)"},
                     "tier1_lossy_head_on_shared_memory": {
                         "when": (f"largest code-block >= {_decoder.T1_SPLIT_TAIL:g} x the compressed bytes per warp "
                                  "slot (one-per-warp route, Tier-2 on the CPU)"),
                         "code_blocks": ("never (EJ2K_T1_SPLIT_HEAD=0)" if _decoder.T1_SPLIT_HEAD == 0 else
                                         _decoder.T1_SPLIT_HEAD if _decoder.T1_SPLIT_HEAD is not None else
                                         f"8 up to {_decoder.T1_SPLIT_SMALL_CB} code-blocks, else 4")}}
    if ok:
        import cupy as cp
        dev = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        rep.update(gpu=props["name"].decode(), compute_capability=dev.compute_capability,
                   memory_mb=props["totalGlobalMem"] // (1 << 20), sms=props["multiProcessorCount"],
                   cupy=cp.__version__)
    rep["host_copies"] = _decoder.pinned_report()
    return rep


