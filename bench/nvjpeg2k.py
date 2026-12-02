"""NVIDIA nvJPEG2000 through ctypes, for the speed and exactness comparison (not used by the library).

The library is found at $NVJPEG2K_DLL, else in the pip wheel's folder (nvidia-nvjpeg2k-cu12: nvidia/nvjpeg2k/bin or
lib in site-packages), else by name on the system search path. Output: one CuPy
array per component (uint8 for precision <= 8, uint16 / int16 up to 16 bits), planar, as nvjpeg2kDecode writes it.
"""
import ctypes as C
import os

import cupy as cp
import numpy as np

def _find_dll():
    env = os.environ.get("NVJPEG2K_DLL")
    if env:
        return env
    import glob
    import site
    name = "nvjpeg2k_0.dll" if os.name == "nt" else "libnvjpeg2k.so.0"
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        for sub in ("bin", "lib"):
            hit = glob.glob(os.path.join(sp, "nvidia", "nvjpeg2k", sub, name))
            if hit:
                return hit[0]
    return name


DLL = _find_dll()


class _Info(C.Structure):
    _fields_ = [("image_width", C.c_uint32), ("image_height", C.c_uint32), ("tile_width", C.c_uint32),
                ("tile_height", C.c_uint32), ("num_tiles_x", C.c_uint32), ("num_tiles_y", C.c_uint32),
                ("num_components", C.c_uint32)]


class _CInfo(C.Structure):
    _fields_ = [("component_width", C.c_uint32), ("component_height", C.c_uint32), ("precision", C.c_uint8),
                ("sgn", C.c_uint8)]


class _Image(C.Structure):
    _fields_ = [("pixel_data", C.POINTER(C.c_void_p)), ("pitch_in_bytes", C.POINTER(C.c_size_t)),
                ("pixel_type", C.c_int), ("num_components", C.c_uint32)]


class NvJpeg2k:
    def __init__(self):
        import cupy  # noqa: F401  (loads the CUDA runtime first)
        rt = os.path.join(os.path.dirname(cupy.__file__), "..", "nvidia", "cuda_runtime", "bin")
        if os.path.isdir(rt):
            os.add_dll_directory(os.path.abspath(rt))
        self.lib = C.CDLL(DLL)
        L = self.lib
        for f in ("nvjpeg2kCreateSimple", "nvjpeg2kDecodeStateCreate", "nvjpeg2kStreamCreate", "nvjpeg2kStreamParse",
                  "nvjpeg2kStreamGetImageInfo", "nvjpeg2kStreamGetImageComponentInfo", "nvjpeg2kDecode",
                  "nvjpeg2kGetProperty"):
            getattr(L, f).restype = C.c_int
        self.handle = C.c_void_p()
        self._check(L.nvjpeg2kCreateSimple(C.byref(self.handle)), "create")
        self.state = C.c_void_p()
        self._check(L.nvjpeg2kDecodeStateCreate(self.handle, C.byref(self.state)), "state")
        self.stream = C.c_void_p()
        self._check(L.nvjpeg2kStreamCreate(C.byref(self.stream)), "stream")

    def close(self):
        """Free the decoder's state, stream and handle (and the GPU memory they hold)."""
        L = self.lib
        for f, h in (("nvjpeg2kStreamDestroy", "stream"), ("nvjpeg2kDecodeStateDestroy", "state"),
                     ("nvjpeg2kDestroy", "handle")):
            v = getattr(self, h, None)
            if v is not None and v.value:
                getattr(L, f)(v)
                setattr(self, h, None)

    def version(self):
        v = []
        for k in (0, 1, 2):
            x = C.c_int()
            self.lib.nvjpeg2kGetProperty(k, C.byref(x))
            v.append(x.value)
        return ".".join(map(str, v))

    @staticmethod
    def _check(st, what):
        if st != 0:
            raise RuntimeError(f"nvJPEG2000 {what}: status {st}")

    def decode(self, data: bytes, stream=None):
        """Decode on `stream` (a cupy.cuda.Stream; None: the default stream) and wait for it."""
        L = self.lib
        data = bytes(data)                         # (a no-op for bytes: parsed from the caller's buffer, no copy)
        self._check(L.nvjpeg2kStreamParse(self.handle, C.c_char_p(data), C.c_size_t(len(data)), 0, 0, self.stream),
                    "parse")
        info = _Info()
        self._check(L.nvjpeg2kStreamGetImageInfo(self.stream, C.byref(info)), "info")
        n = info.num_components
        comps, ptrs, pitches = [], (C.c_void_p * n)(), (C.c_size_t * n)()
        types = set()
        for i in range(n):
            ci = _CInfo()
            self._check(L.nvjpeg2kStreamGetImageComponentInfo(self.stream, C.byref(ci), i), "cinfo")
            if ci.precision <= 8:
                dt, ty = cp.uint8, 0
            elif ci.sgn:
                dt, ty = cp.int16, 2
            else:
                dt, ty = cp.uint16, 1
            types.add(ty)
            with (stream if stream is not None else cp.cuda.Stream.null):
                a = cp.empty((ci.component_height, ci.component_width), dtype=dt)
            comps.append(a)
            ptrs[i] = a.data.ptr
            pitches[i] = ci.component_width * a.itemsize
        if len(types) != 1:
            raise RuntimeError("components of different sample types")
        img = _Image(ptrs, pitches, types.pop(), n)
        cs = C.c_void_p(stream.ptr) if stream is not None else None
        self._check(L.nvjpeg2kDecode(self.handle, self.state, self.stream, C.byref(img), cs), "decode")
        if stream is not None:
            stream.synchronize()
        else:
            cp.cuda.Device().synchronize()
        return comps
