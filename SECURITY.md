# Security

This library parses JPEG 2000 files, which may come from anyone. A file that crashes or hangs the process, makes a
decode read or write outside its buffers, or returns samples that differ from OpenJPEG 2.5.4's is a bug we want to
hear about. A file OpenJPEG rejects but this library decodes is one too.

Please report it privately first: open a GitHub security advisory on this repository ("Report a vulnerability"
under the Security tab). Attach the file if you can, or the smallest version of it that still shows the problem.

What the library does with untrusted input:

- **Header checks first.** Headers are parsed in Python with every read bounds-checked.
- **Declines.** Anything outside the supported subset is declined and decoded by OpenJPEG itself.
- **GPU errors.** A GPU error flag makes the decode fall back to OpenJPEG.
- **Fuzzing.** Every release is fuzzed (`bench/fuzz.py`).

Size limits apply before the expensive work, and a file over them goes to OpenJPEG; `docs/reference.md` lists them.
OpenJPEG's own security is OpenJPEG's: keep libopenjp2 at 2.5.4, the version this library reproduces.
