# exact-gpu-jpeg2000

**A JPEG 2000 decoder for NVIDIA GPUs whose output is identical to OpenJPEG's.**

On a Mac? [exact-jpeg2000-metal](https://github.com/mrluker/exact-jpeg2000-metal) is the version for Apple GPUs
(Metal), held to the same reference: OpenJPEG 2.5.4 built without floating-point contraction.

Every decoded sample, lossless
(5/3) and lossy (9/7), equals what OpenJPEG 2.5.4 returns, bit for bit. Our public benchmark set has 77 files: 14
photographs in three codings, 30 crops and compression rates of one of them, and 5 Sentinel-2 bands. Every one
decodes identically (<!--claim:exact-open-->77/77), and `decode()`, the call you would use, is faster than NVIDIA's
nvJPEG2000 on <!--claim:won-open-->75/77 of them, in a median <!--claim:median-vs-nvj-open-->0.833 of its time
(lossless files <!--claim:median-vs-nvj-open-by-coding#1-->0.692, lossy <!--claim:median-vs-nvj-open-by-coding#2-->0.9). Of
those wins, <!--claim:won-open-close#1-->8 are by under 5%: near ties, several of which change sides from one run to the
next. On the smallest images OpenJPEG on the CPU is as fast or faster, and `decode()` sends those there; every file
where another decoder wins is listed under [Where it loses](#where-it-loses).

Every number here was measured on one PC: a GTX 1070 (8 GB) on Windows 10 with an 8-thread CPU. The library has not
been run on Linux or on newer GPUs yet. How each number is measured and which result file it comes from:
[`docs/CLAIMS.md`](docs/CLAIMS.md).

## Why exact matters

JPEG 2000 is a format used for medical images (DICOM), satellite products, map and book archives, and digital
cinema. In those fields the decoded values are data: they are measured, compared with a baseline, fed to a model,
or kept as the record. A decoder that returns OpenJPEG's samples exactly lets a pipeline move from the CPU to the
GPU without changing a single result:
- test baselines
- checksums of decoded pixels and measurements keep working
- files the GPU path cannot reproduce is intelligently rerouted to the CPU and decoded by OpenJPEG instead, so the output is the same whichever route ran.

nvJPEG2000 returns OpenJPEG's samples on lossless files but not on lossy ones: on the public set it was identical on 0/34 lossy ones, each lossy sample at
most one level off. Both are valid decodes: the JPEG 2000 standard does not fix lossy output to the last bit. If
you only need to look at images, that difference may not matter to you.

Forbidding fused multiply-adds, which exact 9/7 output requires, cost no measurable speed on the lossy 39 MP photo: a
throwaway build with them allowed decoded it in <!--claim:exact-cost-39mp#3-->108.8 ms, against <!--claim:exact-cost-39mp#1-->109 ms for the shipped build, and
its samples were no longer OpenJPEG's. On a lossy 16 MP crop the fused build's median was lower,
<!--claim:exact-cost-16mp#3-->59.8 ms against <!--claim:exact-cost-16mp#1-->61.4 ms, but inside the shipped build's own runs (<!--claim:exact-cost-16mp-spread#1-->60 to
<!--claim:exact-cost-16mp-spread#2-->63.2 ms) and in Tier-1, which fusing does not touch ([CLAIMS.md](docs/CLAIMS.md), exact-cost-16mp). The 9/7 kernels wait on memory, not on arithmetic
([white paper, section 2.3](docs/white-paper.md#23-the-97-path-bit-for-bit)). The other things exactness dictates
(OpenJPEG's order of operations, the declines) were not timed apart.

Big cards gave the same answer. On a rented NVIDIA GeForce RTX 5090 (170 multiprocessors) and an A100-SXM4-80GB (108),
driver 595.112.07, the exact build decoded the lossy 39 MP photo in <!--claim:exact-cost-5090-39mp#1-->19.3 ms against
<!--claim:exact-cost-5090-39mp#3-->20.5 ms for the fused build on the RTX 5090, and in <!--claim:exact-cost-a100-39mp#1-->36 ms against
<!--claim:exact-cost-a100-39mp#3-->36.3 ms on the A100. The 9/7 kernels themselves took <!--claim:exact-cost-5090-39mp-spread#3-->2.2 against
<!--claim:exact-cost-5090-39mp-spread#4-->2.2 ms and <!--claim:exact-cost-a100-39mp-spread#3-->3.52 against <!--claim:exact-cost-a100-39mp-spread#4-->3.49 ms. Over the lossy 4, 16 and 39 MP files on both cards, the two builds'
9/7 kernel times differed by at most <!--claim:exact-cost-bigcards#1-->0.04 ms. The fused build's median decode time lay inside the exact build's own
run-to-run spread in <!--claim:exact-cost-bigcards#2-->5 of <!--claim:exact-cost-bigcards#3-->6 cases, faster on some files and slower on others, and its samples were again
not OpenJPEG's ([CLAIMS.md](docs/CLAIMS.md), exact-cost-5090-*, exact-cost-a100-*). These runs used the development
build, whose 9/7 and colour-transform kernels and compile options are this release's. Lossless decoding, Tier-1 and
Tier-2 are integer arithmetic, which every correct decoder computes the same, so exactness costs nothing there.

## Main results (public data)

<!-- main-table:start -->

Release `release20_20261201`; ms per image, one at a time, RGB 8-bit, public data; this library as `decode()` is called (the route it picks, its own overhead included); fastest of the GPU-memory columns in bold. Identical: every sample equals OpenJPEG 2.5.4's.

| image | coding | this library | nvJPEG2000 | this library, to host | nvJPEG2000, to host | OpenJPEG, 8 threads | identical: this library / nvJPEG2000 |
|---|---|---|---|---|---|---|---|
| photo crop, 1 MP | lossless | **27.2** | 29.5 | 27.8 | 30.2 | 60.3 | yes / yes |
| photo crop, 4 MP | lossless | **62.7** | 87.8 | 64.8 | 90.1 | 249 | yes / yes |
| photo crop, 16 MP | lossless | **131** | 302 | 139 | 310 | 999 | yes / yes |
| photo, 39 MP | lossless | **210** | 676 | 229 | 696 | 2,412 | yes / yes |
| photo crop, 1 MP | lossy | **10.9** | 12.6 | 12.1 | 13.4 | 29.6 | yes / no |
| photo crop, 4 MP | lossy | **20.4** | 22.4 | 22.9 | 24.9 | 114 | yes / no |
| photo crop, 16 MP | lossy | **60.0** | 61.6 | 67.5 | 69.3 | 426 | yes / no |
| photo, 39 MP | lossy | **106** | 128 | 125 | 146 | 1,147 | yes / no |

<!-- main-table:end -->

"To host" includes copying the result into host memory as NumPy arrays (nvJPEG2000's output copied by the same
code). nvJPEG2000 is called through `nvjpeg2kDecode`; on these single-tile photos its other decode paths were no
faster. Every file of the public set, and the method: `bench/bench.py`, results in `bench/results/`.

![exactness](docs/images/exactness.png)

![decode time](docs/images/decode-time.png)

More charts: [lossy decode time](docs/images/decode-time-lossy.png); speed by image size,
[lossless](docs/images/decode-speed-by-size.png) ([log size axis](docs/images/decode-speed-by-size-log.png)) and
[lossy](docs/images/decode-speed-by-size-lossy.png) ([log size axis](docs/images/decode-speed-by-size-lossy-log.png));
[lossy speed by bits per pixel](docs/images/decode-speed-by-bpp.png); many images at once,
[lossless](docs/images/batch-lossless.png) and [lossy](docs/images/batch-lossy.png).

## DICOM WG04 samples

The 40 DICOM WG04 compression samples are public, but their licence is not stated, so they are reported in full and
never counted in a headline number. On them `decode()` is faster than nvJPEG2000 on <!--claim:won-wg04-->30/40, and
all of them (<!--claim:exact-wg04-->40/40) decode identically to OpenJPEG. The full table is in
[the medical write-up](docs/applications/medical.md#results).

## By field

### Satellite imagery (Sentinel-2)

A whole Sentinel-2 L1C product (13 bands and the true-colour image, 722 MB) decodes in
<!--claim:s2-product-t31tcj#1-->3.25 s with one `decode_batch` call, against <!--claim:s2-product-t31tcj#2-->19.27 s for
nvJPEG2000's fastest measured way and <!--claim:s2-product-t31tcj#3-->34.45 s for OpenJPEG on all CPU threads, every
band identical to OpenJPEG. A 10 m band (121 tiles) takes <!--claim:s2-b02-checked#1-->213.4 ms against
<!--claim:s2-b02-checked#2-->2558.1 ms for the fastest of nvJPEG2000's paths and thread counts measured. Data: Copernicus
Sentinel-2, open. **[Satellite write-up →](docs/applications/satellite.md)**

![satellite products](docs/images/satellite-products.png)

### Medical imaging (DICOM series)

A CT series of 133 slices decodes at <!--claim:series-ct-lossless#1-->758 slices per second in one `decode_batch`
call, against <!--claim:series-ct-lossless#2-->49 for nvJPEG2000 (the fastest of 1 to 16 worker threads) and
<!--claim:series-ct-lossless-opj-->171 for OpenJPEG on all CPU threads; an MR perfusion series of 900 small slices at
<!--claim:series-mr-perf-lossless#1-->3568 against <!--claim:series-mr-perf-lossless#2-->57.3. Every slice identical.
Data: CT and MR series from The Cancer Imaging Archive (CC BY), encoded here with OpenJPEG (`docs/DATASETS.md`).
**[Medical write-up →](docs/applications/medical.md)**

![medical series](docs/images/medical-series.png)

### Digital libraries and archives

Every one of the Library of Congress maps decoded on the GPU is identical to OpenJPEG
(<!--claim:heritage-maps-identical-->46/46; they were made by other encoders); a 39 MP map takes
<!--claim:heritage-map-39mp#1-->95.8 ms against <!--claim:heritage-map-39mp#2-->1027.6 ms for OpenJPEG on all CPU
threads. A 356-page Internet Archive book decodes at <!--claim:heritage-book#1-->73.7 pages per second, against
<!--claim:heritage-book#2-->25.9 for nvJPEG2000 and <!--claim:heritage-book#3-->8.8 for OpenJPEG, every page identical.
nvJPEG2000 0.12.0 decoded <!--claim:heritage-maps-nvj-->4/48 of the maps, taking <!--claim:heritage-maps-nvj-range#1-->4.3
to <!--claim:heritage-maps-nvj-range#2-->7.9 times as long as this library on them; it returned an error on every map
with SOP and EPH packet markers, and on our own encodes with those markers
(<!--claim:nvj-sop-eph-open#1-->6/6). **[Libraries and archives write-up →](docs/applications/heritage.md)**

## Where it loses

<!-- losses-table:start -->

Release `release20_20261201`: of the 117 benchmark files, 26 have a decoder faster than `decode()` choosing the route (5 of the 77 open files, 21 of the 40 WG04 samples). ms, one image at a time.

| file | data | decode() | route taken | GPU route | fastest other | its time | decode() slower by |
|---|---|---|---|---|---|---|---|
| bpp-lossy/r2 | open | 70.8 | GPU | 70.6 | nvJPEG2000 | 69.9 | 1.3% |
| sizes/0.0625MP | open | 10.1 | CPU | 10.7 | OpenJPEG, 8 threads | 9.51 | 5.9% |
| sizes/0.125MP | open | 13.9 | GPU | 13.4 | OpenJPEG, 8 threads | 13.0 | 6.3% |
| sizes/2MP | open | 50.4 | GPU | 50.0 | nvJPEG2000 | 49.1 | 2.7% |
| sizes-lossy/0.0625MP | open | 3.92 | CPU | 5.09 | OpenJPEG, 1 thread | 2.37 | 66% |
| medical/CT1_J2KR | WG04 | 11.2 | CPU | 14.8 | OpenJPEG, 8 threads | 11.0 | 1.4% |
| medical/CT2_J2KR | WG04 | 10.9 | CPU | 12.6 | OpenJPEG, 8 threads | 9.69 | 13% |
| medical/MR1_J2KR | WG04 | 13.4 | CPU | 16.0 | OpenJPEG, 8 threads | 12.1 | 10% |
| medical/MR2_J2KR | WG04 | 21.1 | GPU | 21.1 | nvJPEG2000 | 21.1 | 0.0% |
| medical/MR3_J2KR | WG04 | 10.3 | CPU | 12.9 | OpenJPEG, 8 threads | 8.78 | 18% |
| medical/MR4_J2KR | WG04 | 9.17 | CPU | 10.5 | OpenJPEG, 8 threads | 8.69 | 5.5% |
| medical/NM1_J2KR | WG04 | 8.77 | CPU | 10.3 | OpenJPEG, 8 threads | 6.92 | 27% |
| medical/RG3_J2KR | WG04 | 23.3 | GPU | 23.0 | nvJPEG2000 | 22.2 | 4.9% |
| medical/SC1_J2KR | WG04 | 54.6 | GPU | 54.4 | nvJPEG2000 | 50.1 | 8.9% |
| medical/US1_J2KR | WG04 | 16.6 | GPU | 16.6 | OpenJPEG, 8 threads | 15.0 | 11% |
| medical/VL1_J2KR | WG04 | 14.7 | GPU | 14.0 | nvJPEG2000 | 13.9 | 5.3% |
| medical/VL2_J2KR | WG04 | 17.3 | GPU | 17.0 | nvJPEG2000 | 16.9 | 2.1% |
| medical/VL3_J2KR | WG04 | 15.9 | GPU | 15.9 | nvJPEG2000 | 15.1 | 4.8% |
| medical/XA1_J2KR | WG04 | 17.5 | GPU | 17.4 | nvJPEG2000 | 17.1 | 2.7% |
| medical-lossy/CT1_J2KI | WG04 | 4.63 | CPU | 5.11 | OpenJPEG, 1 thread | 3.60 | 29% |
| medical-lossy/CT2_J2KI | WG04 | 3.74 | CPU | 3.66 | OpenJPEG, 1 thread | 2.93 | 28% |
| medical-lossy/MG1_J2KI | WG04 | 44.5 | GPU | 44.1 | nvJPEG2000 | 43.5 | 2.3% |
| medical-lossy/MR1_J2KI | WG04 | 4.11 | CPU | 4.61 | OpenJPEG, 1 thread | 3.32 | 24% |
| medical-lossy/MR3_J2KI | WG04 | 3.26 | CPU | 4.05 | OpenJPEG, 1 thread | 2.33 | 40% |
| medical-lossy/MR4_J2KI | WG04 | 4.97 | CPU | 6.90 | Pillow | 4.09 | 21% |
| medical-lossy/NM1_J2KI | WG04 | 2.78 | CPU | 1.93 | nvJPEG2000 | 0.81 | 244% |

<!-- losses-table:end -->

Most of these are small images, where `decode()` correctly takes OpenJPEG but adds time of its own (reading the
header to choose, and the copy of the samples to GPU memory, which `to_host=True` skips); a few are routed to the
CPU where the GPU would have been faster, or the other way round; on the rest nvJPEG2000 is ahead by a few percent
([small images](docs/images/small-images.png)). Also:

- **GPU memory.** This library needs much more GPU memory than nvJPEG2000 (table below). An image too large for the
  budget (80% of the free GPU memory) goes to OpenJPEG on the CPU: exactly, but at CPU speed (a 750 MP map took
  about three minutes). On a smaller card a whole product takes longer: planned as a 2 GB card, the Sentinel-2
  product above took <!--claim:s2-cards-t31tcj#1-->26.41 s, more than nvJPEG2000's <!--claim:s2-product-t31tcj#2-->19.27 s
  on the full card (as a 4 GB card, <!--claim:s2-cards-t31tcj#2-->12.12 s). Decoding large images on the GPU a group
  of tiles at a time is planned.
- **Long lists on small cards.** `decode_batch` keeps every result in GPU memory until it returns, so on a small
  card a long list can push its last files to OpenJPEG; `decode_batch(..., to_host=True)` copies each result out as
  it is done. See [`EJ2K_GPU_MEMORY_MB`](docs/reference.md).
- **One GPU per process.** The GPU current at the first GPU decode is the one used; a call made while another
  device is current goes to OpenJPEG.
- **Not supported yet:** reduced-resolution and region decoding (what IIIF viewers and map servers ask for), HTJ2K
  (Part 15), and the rest listed under [what "identical" covers](#what-identical-covers); those files go to OpenJPEG.
- **Not tested:** Linux, any GPU but the GTX 1070, GPUs shared with other heavy work.

<!-- memory-table:start -->

`release20_20261201`, `bench/mem_peak.py`; MB of GPU memory for one decode: the peak CuPy allocated during the first decode, the library's estimate (what it checks against the budget, 80% of the free memory), and the decoded samples alone.

| image | peak | estimate | the samples alone |
|---|---|---|---|
| photo crop, 1 MP, RGB 8-bit, lossless | 37 | 113 | 3 |
| photo crop, 4 MP, RGB 8-bit, lossless | 140 | 250 | 11 |
| photo crop, 16 MP, RGB 8-bit, lossless | 544 | 791 | 46 |
| photo, 39 MP, RGB 8-bit, lossless | 1,317 | 1,827 | 112 |
| photo, 39 MP, RGB 8-bit, lossy | 1,112 | 1,783 | 112 |
| Sentinel-2 band B01, 3.4 MP, 4×4 code-blocks | 871 | 945 | 6 |
| Sentinel-2 band B02, 121 MP, 15-bit | 1,318 | 1,841 | 230 |
| Sentinel-2 true colour, 121 MP, RGB 8-bit | 3,772 | 3,814 | 345 |
| Library of Congress map, 160 MP, RGB 8-bit | 3,918 | 4,611 | 459 |

<!-- memory-table:end -->

## What "identical" covers

| | |
|---|---|
| equal to | **OpenJPEG 2.5.4** (libopenjp2) built without floating-point contraction (the reference: MSVC for x86-64, whose build has no fused multiply-add instructions; with GCC or Clang, `-ffp-contract=off`), with its default decoder parameters: all resolutions, all quality layers, any thread count, strict mode; this is how MuPDF and `opj_decompress` call it |
| what is equal | every decoded sample value (`opj_image_t.comps[i].data`, returned in the narrowest type that holds it, or int32); the image box; each component's size, offset, subsampling, precision and signedness |
| for | Part 1 codestreams (`.j2k`, `.j2c`) and JP2 files (`.jp2`): 5/3 and 9/7, RCT, ICT or none; any tiling and offsets; precincts; code-blocks from 4×4 to 1024×4; all six code-block modes; any number of layers and levels; all five progression orders; SOP and EPH; PLT and TLM; ROI (maxshift); subsampled components; signed or unsigned, 1 to 16 bits tested |
| declined to OpenJPEG, never approximated | JP2 palettes and channel definitions; packed packet headers (PPM, PPT); progression order changes (POC); unusual tile-part layouts; HTJ2K (Part 15) and Part 2; coordinates of 2^30 or more; a missing SOP marker or a PTERM failure; an int32 overflow where OpenJPEG's own builds differ |
| rejected | a file OpenJPEG rejects is rejected by both routes (`DecodeError`) |
| OpenJPEG in your process | the CPU route calls libopenjp2 inside the calling process, so a fault in OpenJPEG on a malformed file is a fault in yours: for files you do not trust, decode in a separate process (a worker you can restart), as you would with OpenJPEG itself. One class is refused on every route before OpenJPEG or the GPU sees it (`DecodeError`): a file whose TLM marker lists fewer tile-parts for a tile than the tile has, the extra ones with TNsot 0, on which OpenJPEG 2.5.4 writes past the end of a heap buffer (its tile-part index). None of the 7,304 JPEG 2000 files the tests use (the gate corpus, public datasets, generated files; no fuzzed ones) is refused |
| builds that fuse | a GCC or Clang build with floating-point contraction on (CMake's Release default on ARM: Apple, Graviton, Jetson, Grace) gives other samples on lossy (9/7) files; lossless files are unaffected. On an Apple M4, clang's default build of OpenJPEG 2.5.4 differed from the reference on 474 of the 1,148 gate files, all lossy, and a build with `-ffp-contract=off` matched on all of them (an observation of the Mac port, `docs/CLAIMS.md`) |
| not checked | other OpenJPEG versions (the library warns when the loaded one is not 2.5.4); GCC builds; Clang on x86-64 |

**How it is tested.** Every release is gated on <!--claim:gates#1-->1148 files (OpenJPEG's conformance and
non-regression files, the WG04 samples, Sentinel-2 bands and files made from public photos to cover every coding
option): <!--claim:gates#2-->1012 decode to OpenJPEG's exact samples, <!--claim:gates#3-->136 are declined to OpenJPEG
with a reason (OpenJPEG itself rejects most of them), and <!--claim:gates#4-->0 differ; planned as a 2 GB card, more
large files are declined (<!--claim:gates-2gb#1-->1007 identical, <!--claim:gates-2gb#2-->141 declined). The gates run in
<!--claim:gates#5-->19 modes (every Tier-1 kernel forced, Tier-2 on the CPU and on the GPU, in batches, results copied
to host, and as a 2 GB card). <!--claim:fuzz#1-->80,000 fuzzed inputs per release must each give OpenJPEG's samples or a
decline, never a crash (this release: <!--claim:fuzz#2-->0 findings), and <!--claim:concurrency#1-->1080 decodes from
four threads at once must all be exact (<!--claim:concurrency#2-->0 were not), as must
<!--claim:concurrency-streams#1-->1080 more with one CUDA stream per thread while the cached GPU tables keep being
released (<!--claim:concurrency-streams#2-->0 were not). Per-release results:
`bench/results/release*/gates_round*.json`; the development history:
[`bench/results/HISTORY.md`](bench/results/HISTORY.md).

## Install

```bash
git clone https://github.com/mrluker/exact-gpu-jpeg2000.git
cd exact-gpu-jpeg2000
pip install "cupy-cuda12x[ctk]"   # CuPy with the CUDA 12 runtime and NVRTC from pip
pip install -e .
```

It also needs libopenjp2 2.5.4 (the reference, found through `EJ2K_OPENJPEG`, next to the package or on the
system's search path) and, for speed on many-tile images, the native Tier-2 helper built from `native/`. Step by
step: [Install and decode](docs/getting-started.md).

## Use

```python
import exact_gpu_jpeg2000 as ej2k

img = ej2k.decode("scan.jp2")                  # Image: .components (CuPy; uint8 for 8-bit, uint16 to 16 bits), .info
arr = img.to_array()                            # (H, W, C) when the components have the same size
img.path, img.reason                            # "gpu" or "cpu", and why
imgs = ej2k.decode_batch(paths, to_host=True)   # many files in one GPU pass; NumPy results
print(ej2k.device_report())                     # the GPU, the routes and limits this machine uses
ej2k.configure()                                # optional: measure the routing examples on this machine
```

## Documentation

- [Install and decode](docs/getting-started.md): requirements, libopenjp2, the native helper, the self-check.
- [Every name, option and environment variable](docs/reference.md).
- Write-ups by field: [satellite](docs/applications/satellite.md), [medical](docs/applications/medical.md),
  [libraries and archives](docs/applications/heritage.md).
- [Data sets, sources, licences and hashes](docs/DATASETS.md); [claims and their evidence](docs/CLAIMS.md).
- [Reporting a bug or a security problem](SECURITY.md), [contributing](CONTRIBUTING.md), [changes](CHANGELOG.md).
- [White paper](docs/white-paper.md): the design, the evidence and the measurements.
- For Apple GPUs: [exact-jpeg2000-metal](https://github.com/mrluker/exact-jpeg2000-metal), the Metal version.

## Tested configuration

The only one: Windows 10 (64-bit), an NVIDIA GTX 1070 (8 GB, compute capability 6.1), Python 3.12, CuPy 14.2.0
with the CUDA 12 runtime packages from pip, OpenJPEG 2.5.4 built with MSVC (no floating-point contraction). Nothing in the kernels is specific to
this card, but other GPUs and Linux have not been run with this version's gates (the development build's speed
measurements on an RTX 5090 and an A100 under Linux are above). Version 0.1.4.

## Credit

The decoding arithmetic is ported from OpenJPEG 2.5.4 (Université catholique de Louvain and contributors, BSD
2-clause); Tier-1 is generated mechanically from its `t1.c`. Test data: contains modified Copernicus Sentinel data
2023 and 2024; The Cancer Imaging Archive (LIDC-IDRI, UPENN-GBM); Library of Congress, Geography and Map Division;
the Internet Archive; imagecompression.info. Credits, citations and licences: [`docs/DATASETS.md`](docs/DATASETS.md).

## License

MIT; see [LICENSE](LICENSE). The code ported from OpenJPEG keeps OpenJPEG's BSD 2-clause notice, in
[licenses/OpenJPEG-LICENSE.txt](licenses/OpenJPEG-LICENSE.txt), and its source files' own notices, in
[licenses/OpenJPEG-file-notices.txt](licenses/OpenJPEG-file-notices.txt).
