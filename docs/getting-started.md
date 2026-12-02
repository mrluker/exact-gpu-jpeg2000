# Install and decode

## Requirements

- An NVIDIA GPU of compute capability 5.0 or newer (Maxwell or later), with a driver for CUDA 12.
- Python 3.10 or newer, NumPy, and CuPy with NVRTC (`cupy-cuda12x[ctk]` brings the CUDA runtime and NVRTC from pip;
  no CUDA Toolkit is needed).
- **libopenjp2 2.5.4**, the reference. It decodes the files the GPU path declines and the small images routed to
  the CPU, and the self-check compares against it. Another version works, with a warning, but the CPU route then
  gives that version's samples, which may differ from 2.5.4's on some files.
- Optional: Pillow, for `configure()`, which measures the routing examples on your machine from images Pillow
  encodes (about a minute, once; nothing is measured unless you call it or set `EJ2K_MEASURE=1`). Without it the
  examples measured on the development machine are used.
- Optional: the native Tier-2 helper (`ej2k_t2`), built from `native/ej2k_t2.cpp`. Without it Tier-2 runs on the
  GPU: the samples are the same, single-tile images decode slower.

On a GPU older than Turing (a GTX 10-series card, for example) use the CUDA 12 packages: CUDA 13 dropped those GPUs.

## Install

```bash
git clone https://github.com/mrluker/exact-gpu-jpeg2000.git
cd exact-gpu-jpeg2000
pip install "cupy-cuda12x[ctk]"   # CuPy with the CUDA 12 runtime and NVRTC from pip
pip install -e .
```

### libopenjp2 2.5.4

The library looks for libopenjp2 in this order: the path in `EJ2K_OPENJPEG`, a copy next to the package's own
files, then the system's library search path. Check what it found:

```python
import exact_gpu_jpeg2000 as ej2k
print(ej2k.device_report()["openjpeg"], ej2k.device_report()["openjpeg_is_reference"])
```

Linux distributions often ship an older 2.5.x. To build 2.5.4 from the release source (CMake and a C compiler),
without floating-point contraction: the reference is OpenJPEG built so that no multiply and add are fused into one
instruction (MSVC for x86-64 does not fuse). GCC and Clang fuse by default where the CPU has FMA, as on every ARM
CPU, and such a build gives other samples on lossy (9/7) files: on an Apple M4, clang's default build differed on
474 of the 1,148 gate files (`docs/CLAIMS.md`, arm-fp-contract). Lossless files are unaffected.

```bash
curl -LO https://github.com/uclouvain/openjpeg/archive/refs/tags/v2.5.4.tar.gz
tar xf v2.5.4.tar.gz && cd openjpeg-2.5.4
cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_CODEC=OFF -DCMAKE_C_FLAGS=-ffp-contract=off   # MSVC: leave the flag out
cmake --build build --config Release
export EJ2K_OPENJPEG=$PWD/build/bin/libopenjp2.so      # Windows: build\bin\Release\openjp2.dll
```

To reproduce the benchmarks (`bench/reproduce.py`, `docs/DATASETS.md`), leave out `-DBUILD_CODEC=OFF`: the
photo sets and medical series are made with the `opj_compress` this builds next to the library. The archive's
SHA-256 is in `bench/sources.json`.

conda-forge also packages OpenJPEG (`conda install -c conda-forge openjpeg`); check that the version it installs is 2.5.4.

### The native Tier-2 helper

```bash
tools/build_native.bat     # Windows, MSVC (run from a shell where cl.exe works, or edit the vcvars path)
sh tools/build_native.sh   # Linux or macOS, GCC or Clang
```

Each writes the helper next to the package's files, where it is found automatically; `EJ2K_T2` can point at it
elsewhere. `device_report()["tier2"]` says which Tier-2 route runs, and `tier2_why` why. The Windows build was
run on the test machine; the Linux and macOS script has not been run yet.

## Decode

```python
import exact_gpu_jpeg2000 as ej2k

img = ej2k.decode("scan.jp2")            # a path or bytes
img.components                            # one CuPy array per component, (height, width): uint8 for 8-bit
                                          # samples, uint16 up to 16 bits, int32 above
img.to_array()                            # (H, W, C) when every component has the same size
img.info                                  # per component: size, offset, subsampling, precision, signedness
img.path, img.reason                      # "gpu" or "cpu", and why the CPU route was taken

imgs = ej2k.decode(["a.jp2", "b.j2k", data])   # a list: decoded together, one Image per file
host = ej2k.decode("scan.jp2", to_host=True)   # the same, as NumPy arrays in host memory
ref = ej2k.decode_cpu("scan.jp2")         # OpenJPEG's own decode, NumPy arrays: the reference
```

The samples are OpenJPEG's, with the image's own precision and signedness (a 12-bit image gives values 0 to
4095, in uint16). Each component comes in the narrowest type that holds every value OpenJPEG can return for it;
`dtype="int32"` gives OpenJPEG's own int32 instead. Nothing is converted to 8 bits or to RGB; `to_array()` only
stacks the components.

A file OpenJPEG rejects raises `ej2k.DecodeError`, on both routes.

## Check the GPU

```python
ej2k.self_check()        # decodes built-in codestreams on the GPU and compares with OpenJPEG 2.5.4's samples
ej2k.device_report()     # GPU, OpenJPEG version, Tier-2 route, thresholds, self-check result
```

The self-check also runs once per process before the first GPU decode. If it fails, the GPU path is switched off
with a warning and `decode()` returns OpenJPEG's samples; `img.reason` says why.

## Run the tests

Each file under `tests/` runs as a plain script, which is how they are run for every release:

```bash
pip install -e ".[cuda12,test]"
for t in tests/test_*.py; do python "$t" || echo "FAILED: $t"; done
```

pytest collects them too (`python -m pytest tests`; the `test` extra installs it): all 47 tests passed under
pytest `9.2.0` on 2026-12-02, on the machine of `docs/CLAIMS.md`. The tests need libopenjp2 2.5.4 (`EJ2K_OPENJPEG`), and all but two need an NVIDIA GPU:

- `test_geometry.py` (layout tables against a slow reference) runs on the host only.
- `test_parse_regressions.py` (malformed headers) runs on the host only.
- `test_native.py` needs the native Tier-2 helper.

The test data is the built-in self-check codestreams and one file in `tests/data`. The release gates run over the
full corpus of `docs/DATASETS.md`:

- `python tests/test_geometry.py` compares the geometry on every corpus file.
- `bench/gate.py` and `bench/fuzz.py` are the identity gate and the fuzzer.
- `bench/reproduce.py` runs everything.
