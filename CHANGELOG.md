# Changelog

## 0.1.0 (not released yet)

The first public version: a JPEG 2000 decoder for NVIDIA GPUs whose samples equal OpenJPEG 2.5.4's, lossless (5/3)
and lossy (9/7).

- `decode()`, `decode_batch()` (many files in one GPU pass, optionally copied to host as each is done),
  `decode_cpu()`, `configure()`, `device_report()`, `self_check()`, `clear_caches()`: `docs/reference.md`.
- Files outside the supported subset, and files too large for the GPU memory budget, are decoded by OpenJPEG on the
  CPU, with the reason recorded; a file OpenJPEG rejects is rejected.
- Tested only on Windows 10 with a GTX 1070 (8 GB), Python 3.12, CuPy 14.2 and OpenJPEG 2.5.4 built with MSVC.

How the library got here, step by step: `bench/results/HISTORY.md`.
