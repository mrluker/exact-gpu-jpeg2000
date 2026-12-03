# Changelog

## 0.1.1 (2026-12-03)

A fix for crafted JP2 files only. In a JP2 file whose palette boxes (pclr and cmap) sit outside the jp2h box,
after a box OpenJPEG does not know (a free box, say), OpenJPEG 2.5.4 still applies the palette, while the GPU path
skipped it, so `decode()` could return the codestream's own components where OpenJPEG returns the palette's (a
different number of components, and different samples). Such a file now goes to OpenJPEG, as does any file with a
header box outside jp2h. No ordinary file was affected: none of the 58 JP2 files of the test corpus that OpenJPEG
decodes is decoded differently. The memory size guard for the CPU route comes with the next release.

## 0.1.0 (2026-12-02)

The first public version: a JPEG 2000 decoder for NVIDIA GPUs whose samples equal OpenJPEG 2.5.4's, lossless (5/3)
and lossy (9/7).

- `decode()`, `decode_batch()` (many files in one GPU pass, optionally copied to host as each is done),
  `decode_cpu()`, `configure()`, `device_report()`, `self_check()`, `clear_caches()`: `docs/reference.md`.
- Files outside the supported subset, and files too large for the GPU memory budget, are decoded by OpenJPEG on the
  CPU, with the reason recorded; a file OpenJPEG rejects is rejected.
- Tested only on Windows 10 with a GTX 1070 (8 GB), Python 3.12, CuPy 14.2 and OpenJPEG 2.5.4 built with MSVC.

How the library got here, step by step: `bench/results/HISTORY.md`.
