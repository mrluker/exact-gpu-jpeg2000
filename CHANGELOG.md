# Changelog

## 0.1.3 (2026-12-04)

A fix for crafted files only. A header claiming thousands of components (49 KB of header for 16,384
components) cost tens of seconds of CPU in the GPU path, which builds its layout per component in Python,
before the file went to OpenJPEG anyway. The GPU path now leaves any file with more than 512 components, or more
than 16,384 components counted over all tiles, to OpenJPEG at once (in about 0.1 s for that header). Real files
have far fewer: the test corpus's most is 257 components, and of its 7,304 files only 2 are over these limits,
both already declined.

## 0.1.2 (2026-12-03)

Two fixes for crafted files only. In JP2 files: when a decode ends, OpenJPEG 2.5.4 reads the boxes that follow the
codestream, and it fails the decode on one it cannot read there (a second file appended, an ftyp box, a malformed
header box, a box with an invalid length). The GPU path stopped at the codestream, so for such a file `decode()`
returned an image where OpenJPEG returns an error. Now the GPU path decodes a JP2 file only when what follows its
codestream is fewer than 8 bytes or boxes OpenJPEG skips, and leaves any other file to OpenJPEG. No ordinary file
was affected: of the 58 JP2 files of the test corpus that OpenJPEG decodes, the two this sends to OpenJPEG were
already decoded there.

A file on which OpenJPEG 2.5.4 writes past the end of a heap buffer is refused with `DecodeError` on every route,
before OpenJPEG or the GPU runs. A valid TLM marker sizes each tile's tile-part index in OpenJPEG to the count it
lists for the tile, and a further tile-part with TNsot 0 is written past its end; the result is undefined, and the
process can end. The check follows OpenJPEG's reading of the TLM and of the tile-parts, and where it cannot follow
it exactly, it refuses: of 1,500 fuzzed files with a TLM checked against an AddressSanitizer build of OpenJPEG, it
refuses all 165 that overflow and 14 more, which OpenJPEG fails on. None of the 7,304 JPEG 2000 files the tests
use (the gate corpus, public datasets, generated files; no fuzzed ones) is refused. OpenJPEG runs in the calling
process, so for files you do not trust, decode in a separate one.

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
