# Claims and where they come from

Every number this project states about itself, with what it is compared against, the machine, the release, and the
result file it is computed from. `tools/doc_numbers.py` recomputes each value from that file and fails when a row
here, or a number tagged `<!--claim:id-->` in the README or the docs, does not match; in the README, the field
write-ups and the white paper, every other measured number must sit in a generated table or be marked as a
measurement of an earlier step. Rows are updated at every release. A claim whose evidence is still being checked
would be listed under "Pending" and used nowhere; there is none at this release.

**Machine for every row below:** NVIDIA GeForce GTX 1070 (Pascal, sm_61, 8 GB) on PCIe 3.0 x8, Intel Skylake CPU
(family 6 model 94, 4 cores / 8 threads), Windows 10, CuPy 14.2.0, OpenJPEG 2.5.4 built from source as the reference
(MSVC for x86-64; its disassembly, `dumpbin /disasm`, holds no fused multiply-add instruction),
nvJPEG2000 0.12.0. One GPU only, except the rows of "Rented big cards" below (an RTX 5090 and an A100). Each release
folder's `run.json` records the commit, the driver, the operating system and the GPU of the run.

**How times are taken:** from the file's bytes in host memory to the decoded samples; "GPU" means the result is left
in GPU memory, "to host" means it is copied to host memory as NumPy arrays (nvJPEG2000's output by the same code).
One image at a time (`bench/bench.py`): every decoder decodes the file once to warm up, then seven timed decodes, of
which the median is kept; a CPU decode over 2 s is timed once. Before each GPU decoder runs, its cached memory is
released and the GPU runs a warm-up kernel so that its clock is up; the SM clock before and after the warm-up and
after the timed runs is stored with each result. This library runs first after the CPU decoders, so a clock that
has not come up counts against it, never against nvJPEG2000. Both GPU decoders read the compressed bytes from the
caller's buffer; no copy of the input is timed. Whole folders and series (`bench/tile_batch.py`,
`bench/batch_bench.py`, `bench/nvj_series.py`) and single large files (`bench/nvj_check.py`, `bench/nvj_paths.py`)
record their run counts in their result files. `decode()` rows are the library as a user calls it: the route it
picks and its own overhead included.

**nvJPEG2000, how it was called:** `nvjpeg2kDecode` with a default handle for every file. On the multi-tile
satellite files also `nvjpeg2kDecodeImage` with decode parameters and `nvjpeg2kDecodeTile` tile by tile on 1, 2, 4,
8, 16, 24 and 32 host threads, each with its own state and stream (`bench/nvj_paths.py`); where that was faster, the
faster time is the one compared (it was, on every multi-tile file). On single-tile photos the paths were within a
fraction of a percent of `nvjpeg2kDecode` (`nvj-paths-single-tile`). For many files at once: worker threads, each
with its own decoder and stream (1, 2 and 4 for whole products, 2, 4, 8 and 16 for batches of photos, 1 to 16 for
DICOM series), and for whole products and the book also each file in turn tile by tile on 16, 24 and 32 threads;
the fastest is compared. "Fastest" means the fastest of these paths and thread counts: every handle came from
`nvjpeg2kCreateSimple`, so nvJPEG2000's default allocators and backend; custom allocators, other backends and its
memory padding settings were not tried. nvJPEG2000 0.12.0's header (`nvjpeg2k.h`, build 58) declares no call that
decodes more than one image: its decode calls (`nvjpeg2kDecode`, `nvjpeg2kDecodeImage`, `nvjpeg2kDecodeTile`) each
take one parsed codestream.

## Current claims (release 20, 2026-12-01)

Results: `bench/results/release20_20261201/`, written by `bench/reproduce.py` on commit 8592974 (gates and fuzzing in
`gates_round.json`, the cost of exactness in `fmad_cost.json`); `concurrency-old-code` is from
`bench/results/release19_20261201/`.

The commit ids in these docs (8592974 here, 14d9cd2 for the code before the third audit's fixes) are from
the private development history and do not exist in the public repository. What ties the results to the code is
the source id in `run.json` (SHA-256 over every file under `src/` and `native/`). Release 20 measured the source of
0.1.0.dev0. Version 0.1.0 changes one file of it, `src/exact_gpu_jpeg2000/__init__.py`: the version string,
`device_report()`'s text when `EJ2K_T1_SPLIT_HEAD=0`, and `self_check()` no longer running the check twice when it
is a process's first call. No decode code changed, so release 20's times and counts stand, and release 21 re-ran
every identity check on 0.1.0's source (the next section). `python bench/reproduce.py --source-id` on this tree must
print the `source_id` that `bench/results/release21_20261202/run.json` records; `source_vs_release20.json` in that
folder lists both sources file by file (each side's lines hash to the `source_id` of its release's `run.json`,
which `tools/doc_numbers.py` checks).

| id | value | dataset | claim | compared with | source |
|---|---|---|---|---|---|
| exact-open | 77/77 | public general set | Every file of the public general benchmark set decodes to exactly OpenJPEG's samples | OpenJPEG 2.5.4, sample by sample | `bench.json` |
| won-open | 75/77 | public general set | Files of the 77 on which `decode()` is faster than nvJPEG2000 (GPU result; its fastest measured path) | nvJPEG2000 0.12.0, same files | `bench.json`, `nvj_paths.json` |
| median-vs-nvj-open | 0.833 | public general set | Median time of `decode()` relative to nvJPEG2000 over those 77 files (below 1 is faster) | same | same |
| won-open-gpu-route | 75/77 | public general set | The same count for the GPU route forced (`decode_gpu`), for reference | same | same |
| median-vs-nvj-open-gpu-route | 0.83 | public general set | The same median for the GPU route forced | same | same |
| exact-wg04 | 40/40 | WG04 (licence not stated) | Every DICOM WG04 sample decodes to exactly OpenJPEG's samples | OpenJPEG 2.5.4 | `bench.json` |
| won-wg04 | 30/40 | WG04 (licence not stated) | WG04 samples of the 40 on which `decode()` is faster than nvJPEG2000; stated next to every headline count | nvJPEG2000 0.12.0 | same |
| nvj-exact-open | 43/43 / 0/34 | public general set | nvJPEG2000 files identical to OpenJPEG: lossless / lossy (it decodes every lossy one; samples at most one level off) | OpenJPEG 2.5.4, sample by sample | same |
| nvj-exact-wg04 | 20/20 / 1/20 | WG04 (licence not stated) | nvJPEG2000 WG04 samples identical to OpenJPEG: lossless / lossy | OpenJPEG 2.5.4 | same |
| photo-39mp-lossless | 210.1 / 676.4 / 2412.1 | public general set | A 39 MP lossless photo: ms, `decode()` / nvJPEG2000 / OpenJPEG on 8 threads | nvJPEG2000 0.12.0, OpenJPEG 2.5.4 | same, `ladder-L-rgb8/big_building.j2k` |
| photo-39mp-lossy | 106.1 / 127.5 / 1147.3 | public general set | The 39 MP photo, lossy: as above | same | same, `ladder-Y-rgb8/big_building.j2k` |
| lossy-39mp-gpu | 105.9 / 127.5 | public general set | A 39 MP lossy photo: ms, the GPU route / nvJPEG2000 (GPU result) | nvJPEG2000 0.12.0 | same |
| lossless-16mp-gpu | 131 / 301.6 | public general set | A 16 MP lossless photo: ms, the GPU route / nvJPEG2000 | same | same, `sizes/16MP.j2k` |
| lossless-39mp-gpu | 210.7 / 676.4 | public general set | A 39 MP lossless photo: ms, the GPU route / nvJPEG2000 | same | same |
| lossy-39mp-host | 125.3 / 145.8 | public general set | The 39 MP lossy photo with the result copied to host memory: ms, `decode(to_host=True)` / nvJPEG2000 | nvJPEG2000's output copied by the same code | same |
| lossy-16mp-host | 67.5 / 69.3 | public general set | A 16 MP lossy photo, result in host memory: ms, as above | same | same, `sizes-lossy/16MP.j2k` |
| median-vs-nvj-open-by-coding | 0.692 / 0.9 | open benchmark set | `decode()`'s time over nvJPEG2000's (its fastest measured path), median over the lossless files / the lossy ones | nvJPEG2000 0.12.0 | `bench.json`, `nvj_paths.json` |
| won-open-close | 8 / 75 | open benchmark set | Files `decode()` is faster on by less than 5% / all the files it is faster on (near ties: several change sides from one run to the next) | nvJPEG2000 0.12.0 | `bench.json`, `nvj_paths.json` |
| gates-2gb | 1007 / 141 | gate corpus | The gate mode planning as a 2 GB card: files decoded identically / declined to OpenJPEG (more large files declined than on the full card) | OpenJPEG 2.5.4 | `gates_round*.json` |
| route-per-file | 1.035 / 1.66 / 1.051 / 2.15 | all 117 benchmark files | Each file's time over the fastest of the three routes on that file: `decode()` choosing, mean / worst; always the GPU route, mean / worst | the library's own routes | `bench.json` |
| route-totals | 6654 / 6623 / 6657 | all 117 benchmark files | Every benchmark file one at a time, summed: ms, `decode()` choosing / always the fastest of its three routes / always the GPU route | the library's own routes | `bench.json` |
| nvj-paths-single-tile | 0.6 | public general set | Single-tile photos: how far `nvjpeg2kDecode` was above nvJPEG2000's fastest path, at most, % | nvJPEG2000's other paths | `nvj_paths_photos.json` |
| gates | 1148 / 1012 / 136 / 0 / 19 | the gate corpus | Files / identical on the GPU / declined to OpenJPEG / different or failed (in any mode) / gate modes | OpenJPEG 2.5.4, hash of every sample, size and offset | `gates_round.json` |
| declined-opj-rejects | 83/136 | the gate corpus | Of the declined files, those OpenJPEG itself rejects | OpenJPEG 2.5.4 | `gates_round.json`, `survey.json` |
| fuzz | 80000 / 0 | fuzzed seeds | Fuzzed inputs in the release's eight runs / findings (a crash, a hang, a wrong result) | OpenJPEG 2.5.4 | `gates_round.json` |
| concurrency | 1080 / 0 | 15 corpus files | Decodes from 4 threads at once (`decode()`, the GPU route, the queued Tier-1 kernel forced, `decode_batch`, the routing measurement running) / different or failed | OpenJPEG 2.5.4 | `concurrency.json` |
| concurrency-old-code | 1800 / 46 | 15 corpus files | The same gate on the code before the fix (one Tier-1 queue counter shared by every launch): decodes / different or failed | OpenJPEG 2.5.4 | `concurrency_old_code.json` |
| concurrency-streams | 1080 / 0 / 386564 | 15 corpus files | The same gate with one CUDA stream per thread while another thread keeps releasing the cached GPU tables (`--streams --drop-tables`): decodes / different or failed / table releases during the run | OpenJPEG 2.5.4 | `concurrency_streams.json` |
| r1-old-new | 3 / 0 / 3 | generated image | The test that forces a table release under a queued Tier-1 kernel (`test_dropped_tables_are_not_reused_under_a_queued_kernel`): runs with wrong samples on the code before the fix (14d9cd2) / on this code / runs on each | OpenJPEG 2.5.4 | `r1_old_vs_new.json` |
| exact-cost-39mp | 109 / 109 / 108.8 / off by 1 | public general set | What exactness costs, lossy 39 MP photo: ms per GPU decode of the shipped build / a control build with `--fmad=true` alone (same arithmetic) / a build with fused multiply-adds allowed, and that build's samples against OpenJPEG's | the same source built three ways, median of 4 alternating runs of 9 decodes | `fmad_cost.json` |
| exact-cost-4mp | 20.5 / 20.6 / 20.6 / off by 1 | public general set | The same for a lossy 4 MP crop | same | same |
| exact-cost-16mp | 61.4 / 61.2 / 59.8 / off by 1 | public general set | The same for a lossy 16 MP crop | same | same |
| exact-cost-16mp-spread | 60 / 63.2 / 10.02 / 9.95 | public general set | The 16 MP crop: the shipped build's own runs, fastest / slowest (ms); the summed 9/7 kernel time (ms), shipped / fused | same | same |
| s2-identical | 64/64 / 64/64 | Sentinel-2 | Every file of the five product batches: identical to OpenJPEG / decoded on the GPU | OpenJPEG 2.5.4 | `sat_batch_ours_*.json` |
| s2-product-t31tcj | 3.25 / 19.27 / 34.45 | Sentinel-2 | A whole L1C product (13 bands and TCI, 722 MB): seconds, ours (one decode_batch call) / nvJPEG2000 (its fastest measured way) / OpenJPEG 2.5.4 (all CPU threads, one band each) | nvJPEG2000 0.12.0, OpenJPEG 2.5.4 | `sat_batch_ours_*.json`, `sat_batch_nvj_*.json` |
| s2-product-t33uwp-l1c | 2.18 / 14.42 / 19.72 | Sentinel-2 | The L1C product of the other tile (T33UWP 2023): seconds, as above | same | same |
| s2-product-l2a-10m | 1.67 / 19.58 / 17 | Sentinel-2 | The 7 files of an L2A product's 10 m folder: seconds, as above | same | same |
| s2-product-l2a-20m | 1.46 / 2.83 / 9.44 | Sentinel-2 | The 14 files of its 20 m folder: seconds, as above | same | same |
| s2-product-l2a-60m | 0.54 / 0.83 / 1.36 | Sentinel-2 | The 15 files of its 60 m folder: seconds, as above | same | same |
| s2-cards-t31tcj | 26.41 / 12.12 | Sentinel-2 | The L1C T31TCJ product planned as a 2 GB / a 4 GB card (`EJ2K_GPU_MEMORY_MB`): seconds, one decode_batch call | the 8 GB card, nvJPEG2000 | `cards/cap*_*.json` |
| s2-cards-l2a-20m | 6.8 / 1.46 | Sentinel-2 | The L2A 20 m folder, as above | same | same |
| s2-cards-l2a-20m-tohost | 1.6 / 1.6 | Sentinel-2 | The L2A 20 m folder with `decode_batch(..., to_host=True)`, as a 2 GB / 4 GB card | same | `cards/cap*_tohost_*.json` |
| s2-b02-checked | 213.4 / 2558.1 / 4209 | Sentinel-2 | A 10 m band (10980 x 10980, 15-bit, 121 tiles): ms, ours / nvJPEG2000's fastest path / its `nvjpeg2kDecode` | nvJPEG2000 0.12.0 | `ours_check.json`, `nvj_paths.json` |
| s2-b08-checked | 232.5 / 2677.5 / 4329 | Sentinel-2 | Another 10 m band (B08), as above | same | same |
| s2-t31tcj-b02-checked | 346.9 / 3601.1 / 4459.2 | Sentinel-2 | The B02 band of another tile and year (T31TCJ 2024), as above | same | same |
| s2-l2a-b02-checked | 231.7 / 2652.9 / 4261.9 | Sentinel-2 | The B02 band of the L2A product, as above | same | same |
| s2-tci-checked | 515.7 / 2344.8 / 3246.4 | Sentinel-2 | The true-colour image (10980 x 10980, 8-bit RGB), as above | same | same |
| s2-b05-gpu | 104.9 / 201.3 / 285.3 | Sentinel-2 | A 20 m band (5490 x 5490, 473,344 code-blocks), as above | same | same |
| s2-b01-gpu | 39.5 / 49.5 / 82.9 | Sentinel-2 | A 60 m band (1830 x 1830, 100 tiles, 210,454 code-blocks of 4 x 4), as above | same | same |
| s2-nvj-tile-gain | 1.2 / 1.7 | Sentinel-2 | nvJPEG2000's `nvjpeg2kDecode` over its fastest path on those files: lowest / highest | nvJPEG2000's own paths | `nvj_paths.json` |
| series-ct-lossless | 758 / 49 | TCIA series | A 133-slice CT series (512 x 512, signed 16-bit), lossless: slices per second, ours (one decode_batch call) / nvJPEG2000 (best of 1, 2, 4, 8, 16 worker threads) | nvJPEG2000 0.12.0 | `ours_series.json`, `nvj_series.json` |
| series-mr-t2-lossless | 1576 / 78.1 | TCIA series | A 192-slice MR series (320 x 256, 16-bit), lossless: as above | same | same |
| series-mr-perf-lossless | 3568 / 57.3 | TCIA series | A 900-slice MR perfusion series (128 x 128, 12-bit), lossless: as above | same | same |
| series-ct-lossy | 727 / 67.5 | TCIA series | The CT series encoded lossy (9/7, rate 10): as above | same | same |
| series-mr-t2-lossy | 1765 / 114.2 | TCIA series | The MR T2 series, lossy: as above | same | same |
| series-mr-perf-lossy | 4532 / 227.2 | TCIA series | The MR perfusion series, lossy: as above | same | same |
| series-ct-lossless-opj | 171 | TCIA series | OpenJPEG 2.5.4 on the lossless CT series: slices per second with all CPU threads, one slice and one thread each (its best throughput here) | the CPU reference | `series_ours.json` |
| series-mr-t2-lossless-opj | 874 | TCIA series | The same for the lossless MR T2 series | same | same |
| series-mr-perf-lossless-opj | 1653 | TCIA series | The same for the lossless MR perfusion series | same | same |
| series-ct-lossy-opj | 411 | TCIA series | The same for the lossy CT series | same | same |
| series-mr-t2-lossy-opj | 1259 | TCIA series | The same for the lossy MR T2 series | same | same |
| series-mr-perf-lossy-opj | 2817 | TCIA series | The same for the lossy MR perfusion series | same | same |
| slice-ct-lossless | 14 / 22.5 | TCIA series | One lossless CT slice alone on the GPU route: ms, ours / nvJPEG2000 (median of 21) | nvJPEG2000 0.12.0 | `ours_series.json`, `nvj_series.json` |
| slice-mr-perf-lossless | 10.9 / 17.9 | TCIA series | One lossless 128 x 128 perfusion slice alone: ms, ours / nvJPEG2000 | same | same |
| heritage-maps-identical | 46/46 | Library of Congress maps | Maps decoded on the GPU that equal OpenJPEG's samples, of those decoded there | OpenJPEG 2.5.4 | `maps_ours.json` |
| heritage-maps-gpu | 46/48 | Library of Congress maps | Maps `decode()` decodes on the GPU, of all 48 (the others do not fit this card and go to OpenJPEG) | | same |
| heritage-map-39mp | 95.8 / 1027.6 | Library of Congress maps | A 39 MP map (7340 x 5340 RGB): ms, `decode()` / OpenJPEG on all CPU threads | OpenJPEG 2.5.4 | same |
| heritage-maps-vs-opj | 5.9 / 11.1 / 14.3 | Library of Congress maps | The maps on the GPU route: OpenJPEG on all CPU threads over `decode()`, lowest / median / highest | OpenJPEG 2.5.4 | same |
| heritage-map-largest | 9.42 / 7.72 / cpu | Library of Congress maps | The largest map OpenJPEG was timed on: seconds, `decode()` / OpenJPEG called directly, and the route `decode()` took | OpenJPEG 2.5.4 | same |
| heritage-maps-nvj | 4/48 | Library of Congress maps | Maps nvJPEG2000 decodes, of all 48 (the others return status 3 from its decode call; see nvj-sop-eph-open) | nvJPEG2000 0.12.0 | `maps_nvj.json` |
| heritage-maps-nvj-range | 4.3 / 7.9 | Library of Congress maps | On the maps nvJPEG2000 decodes: its time over `decode()`'s, lowest / highest | nvJPEG2000 0.12.0 | `maps_ours.json`, `maps_nvj.json` |
| heritage-map-nvj-100mp | 214.4 / 1696.3 | Library of Congress maps | A 100 MP map nvJPEG2000 does decode: ms, `decode()` / nvJPEG2000 | nvJPEG2000 0.12.0 | same |
| heritage-book-identical | 356/356 | Internet Archive book | Page images equal to OpenJPEG's samples | OpenJPEG 2.5.4 | `book_ours.json` |
| heritage-book | 73.7 / 25.9 / 8.8 | Internet Archive book | 356 page images: pages per second, ours (`decode_batch` on 16 pages at a time) / nvJPEG2000 (its fastest measured way) / OpenJPEG (all CPU threads, one page each) | nvJPEG2000 0.12.0, OpenJPEG 2.5.4 | `book_ours.json`, `book_nvj.json` |
| heritage-book-2gb | 356 / 356 / 48.4 | Internet Archive book | The book planned as a 2 GB card (`EJ2K_GPU_MEMORY_MB=2048`), 16 pages per call: pages identical / pages decoded on the GPU / pages per second | OpenJPEG 2.5.4 | `cards/cap2048_book.json` |
| nvj-sop-eph-open | 6/6 / 12/12 | public general set | nvJPEG2000 0.12.0 on the corpus's own encodes of the public photos: files with SOP and EPH markers it returned status 3 for / files without them it decoded | nvJPEG2000 0.12.0 | `nvj_markers_open.json` |

Datasets (`docs/DATASETS.md`): the **public general set** is the 77 files of the benchmark from public sources: 14
photographs of imagecompression.info in three codings (lossless RGB, lossless 16-bit gray, lossy RGB), 30 crops and
compression rates of one of them, and five Sentinel-2 bands. The photographs are freely redistributable under that
site's stated terms (not for sale); Sentinel-2 data are open. **WG04** is the 40 DICOM WG04 samples, whose licence
is not stated: tested and reported in full, never counted in a headline number.

## Version 0.1.0's source (release 21, 2026-12-02)

Results: `bench/results/release21_20261202/`, written by `bench/reproduce.py --stages
fetch,survey,gate,fuzz,concurrency --fuzz-cases 10000` on the source of version 0.1.0: the data check, OpenJPEG's
reference decodes, the gates in all 19 modes, the fuzzing and the concurrency gates, on the same machine as release
20. The benchmarks, the card runs, the memory measurement, the stage profile and the cost of exactness were not
re-run: they are release 20's, on a source that differs only as `source-v010` says.

| id | value | dataset | claim | compared with | source |
|---|---|---|---|---|---|
| source-v010 | 15 / 1 | the library's source | Files under `src/` and `native/` / files that differ from release 20's source (`src/exact_gpu_jpeg2000/__init__.py`) | release 20's `run.json` | `source_vs_release20.json` |
| gates-v010 | 1148 / 1012 / 136 / 0 / 19 | the gate corpus | As `gates`, on 0.1.0's source: files / identical on the GPU / declined to OpenJPEG / different or failed (in any mode) / gate modes | OpenJPEG 2.5.4, hash of every sample, size and offset | `gates_round.json` |
| fuzz-v010 | 80000 / 0 | fuzzed seeds | As `fuzz`, on 0.1.0's source: fuzzed inputs / findings | OpenJPEG 2.5.4 | `gates_round.json` |
| concurrency-v010 | 1080 / 0 | 15 corpus files | As `concurrency`, on 0.1.0's source: decodes / different or failed | OpenJPEG 2.5.4 | `concurrency.json` |
| concurrency-streams-v010 | 1080 / 0 / 249879 | 15 corpus files | As `concurrency-streams`, on 0.1.0's source: decodes / different or failed / table releases during the run | OpenJPEG 2.5.4 | `concurrency_streams.json` |

### Observed elsewhere, not from these results

- **arm-fp-contract.** "Identical to OpenJPEG 2.5.4" means OpenJPEG built without floating-point contraction. The
  Mac port measured OpenJPEG 2.5.4 built with clang on an Apple M4: with CMake's Release default
  (`-ffp-contract=on`) the library holds 92 fused multiply-adds and its samples differ from this project's reference
  hashes on 474 of the 1,148 gate files, all lossy (9/7); built with `-ffp-contract=off` it matches on all 1,148.
  Lossless files are unaffected. Source: the Mac port's run on 2026-12-02; its results file will be published with
  it, and this becomes a row then.

### Why, in plain words

- **exact-open, exact-wg04, gates.** The library reproduces OpenJPEG's integer and floating-point arithmetic step
  for step on the GPU (no fused multiply-adds, the same order of operations), so its output is the same file a CPU
  pipeline built on OpenJPEG would produce. For anyone who must show that a faster system gives the same pixels as
  the validated one (medical archives, scientific processing chains, regression tests), "the same" means bit for
  bit, not "close". What it does not reproduce, it declines to OpenJPEG itself.
- **won-open, median-vs-nvj-open, won-wg04.** Most of the time in a JPEG 2000 decode goes into the bit-plane
  decoder (Tier-1), which is sequential within each code-block; the library schedules many code-blocks per GPU
  warp, longest first, and picks one of five Tier-1 kernels from each image's shape. The files where another
  decoder is faster than `decode()` are listed in the README's "Where it loses" table, generated from the same
  `bench.json`: mostly small images, where OpenJPEG on the CPU is as fast or faster and `decode()` takes it, and
  WG04 samples where nvJPEG2000 is ahead by a few percent. Several are within a few percent either way and change
  sides from one release run to the next.
- **concurrency, concurrency-old-code.** The second audit found that the queued Tier-1 kernel's counter was shared
  by every launch, so decodes from several host threads at once could take each other's code-blocks. Each launch
  now has its own; the gate that found it runs in every release.
- **concurrency-streams, r1-old-new.** The third audit found that releasing the cached GPU tables (the memory
  budget, from any thread) could free a table a Tier-1 kernel queued on another stream was still to read. A decode
  now holds the tables it reads until it returns. The gate with one stream per thread gave no wrong result on the
  old code either (its threads seldom use one layout at the same moment); the test forces that moment.
- **series-\*.** A series is hundreds of small images. `decode_batch` puts the code-blocks of every slice into one
  Tier-1 launch, so the GPU is full even though each slice alone would occupy a fraction of it. nvJPEG2000 decodes
  one image per call (its 0.12.0 header declares no call for more): its time per slice is almost all waiting for the GPU, and more worker threads with their own
  decoders and streams gain little; the clock and memory use recorded with its runs rule out a low clock or paging.
  Every slice decoded by the library is identical to OpenJPEG's.
- **s2-\*.** Sentinel-2's 60 m and 20 m bands are cut into tiles of tiny code-blocks; the work is in reading packet
  headers and setting up hundreds of thousands of blocks, not in the GPU kernels. The library reads the tiles'
  packet headers on all CPU threads and does the per-block setup in native code, then decodes all tiles of a band
  in one pass per stage. nvJPEG2000 was fastest on these files decoding the tiles itself on several threads (the fastest
  count measured per file is the time compared). The library needs much more GPU memory than nvJPEG2000 (s2-cards-*: a smaller card is slower).
- **heritage-\*, nvj-sop-eph-open.** Archive masters are large and usually tiled, so the same multi-threaded
  Tier-2 and Tier-1 scheduling that helps on satellite bands applies. Two maps do not fit the GPU of this card and
  are decoded by OpenJPEG instead, exactly but slowly. nvJPEG2000 0.12.0 returned status 3
  (NVJPEG2K_STATUS_BAD_JPEG) from its decode call on every map that uses SOP and EPH markers and on every file of
  ours encoded with them, and decoded every file without them; its documentation states no such limit, so this is
  an observation on that version, reproducible with `bench/nvj_markers.py`. These files were made by other encoders
  than OpenJPEG (their comment markers name LuraWave and Kakadu), which makes them a test of exactness on other
  encoders' output.
- **exact-cost-39mp, exact-cost-4mp.** Forbidding fused multiply-adds costs no measurable speed (the other things
  exactness dictates, OpenJPEG's order of operations and the declines, were not timed apart). Allowing them in the 9/7
  path (a throwaway build, never shipped) moved the decode time no more than the control build, whose arithmetic is
  unchanged, moved it, while its samples stopped being OpenJPEG's (off by up to one level, as nvJPEG2000's are). The
  summed time of the 9/7 kernels barely changed on any of the four files measured (1, 4, 16 and 39 MP): they wait
  on memory, not on arithmetic. Measured on this release's source by `bench/reproduce.py`. On the 16 MP crop
  (exact-cost-16mp) the fused build's median was lower, but within the spread of the shipped build's own runs and
  in Tier-1 time, which fusing does not touch (exact-cost-16mp-spread).
- **lossy-39mp-host, lossy-16mp-host.** Copying the result to host memory goes into page-locked arrays from a pool,
  at the link's full rate. nvJPEG2000's output is copied with the same code in the benchmark, so these rows compare
  decoders, not copy methods.
- **route-totals.** `decode()` predicts the fastest route from the image's header; the sum over every benchmark file
  shows what the prediction costs against always choosing right, and route-per-file the same file by file (a
  sum is dominated by the large files, where every route choice is the GPU).

## Rented big cards (2026-12-04)

Results: `bench/results/bigcards_20261204/rtx5090/` and `.../a100/`, each with its `run.json`: an NVIDIA GeForce RTX
5090 (Blackwell, sm_120, 170 multiprocessors; 12 CPUs of a RunPod container) and an NVIDIA A100-SXM4-80GB (Ampere,
sm_80, 108 multiprocessors; 27 CPUs on the GPU's NUMA node), driver 595.112.07, Linux, CUDA 12 toolkit wheels, CuPy
14.2.0, the reference OpenJPEG 2.5.4 built without fast-math and without floating-point contraction
(`CMAKE_BUILD_TYPE=None`, `-O3 -ffp-contract=off`). `bench/fmad_cost.py`, one run per build, interleaved exact /
fmad / fmad_ops / exact / fmad_ops / fmad / exact; each run is the median of 9 decodes after a warm-up. These runs
used the development build (private commits, named in `run.json`), whose 9/7 and colour-transform kernels are 0.1.4's,
unchanged, compiled with the same options as 0.1.4: `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`
through NVRTC directly (0.1.3 and earlier compiled through CuPy's RawModule, which adds `-ftz=true`).

| id | value | dataset | claim | compared with | source |
|---|---|---|---|---|---|
| exact-cost-5090-39mp | 19.3 / 21.3 / 20.5 / off by 1 | public general set | RTX 5090, lossy 39 MP photo: ms per GPU decode of the exact build / `--fmad=true` alone (same arithmetic) / fused multiply-adds allowed, and that build's samples against OpenJPEG's (medians of the runs) | the same source built three ways | `bigcards_20261204/rtx5090/fmad_cost.json` |
| exact-cost-5090-16mp | 13.1 / 12.3 / 12.7 / off by 1 | public general set | The same for a lossy 16 MP crop | same | same |
| exact-cost-5090-4mp | 6.8 / 6.8 / 6.7 / off by 1 | public general set | The same for a lossy 4 MP crop | same | same |
| exact-cost-5090-39mp-spread | 19.2 / 20.6 / 2.2 / 2.2 | public general set | RTX 5090, 39 MP photo: the exact build's own runs, fastest / slowest (ms); the summed 9/7 kernel time (ms), exact / fused | same | same |
| exact-cost-a100-39mp | 36 / 32.1 / 36.3 / off by 1 | public general set | A100, lossy 39 MP photo, as exact-cost-5090-39mp | same | `bigcards_20261204/a100/fmad_cost.json` |
| exact-cost-a100-16mp | 23.3 / 20.3 / 20.3 / off by 1 | public general set | The same for the 16 MP crop | same | same |
| exact-cost-a100-4mp | 13 / 13 / 12.9 / off by 1 | public general set | The same for the 4 MP crop | same | same |
| exact-cost-a100-39mp-spread | 35.5 / 36.4 / 3.52 / 3.49 | public general set | A100, 39 MP photo: the exact build's own runs, fastest / slowest (ms); the summed 9/7 kernel time (ms), exact / fused | same | same |
| exact-cost-bigcards | 0.04 / 5 / 6 | public general set | Both cards, the three lossy files: the largest difference of the summed 9/7 kernel time, exact against fused (ms, medians) / file and card pairs whose fused median decode time lies inside the exact build's fastest-to-slowest runs / pairs | same | both `fmad_cost.json` |

- **exact-cost-5090-\*, exact-cost-a100-\*, exact-cost-bigcards.** The 9/7 kernels, the only code that fusing changes,
  took the same time in both builds on both cards (at most 0.04 ms apart). The whole-decode medians moved both ways
  by more than that: Tier-1 and the host side vary from run to run, and the A100's 16 MP crop shows it best: the
  exact build's own three runs spread from 20.1 to 24 ms. The one pair outside that spread is the RTX 5090's 4 MP
  crop, where the fused median was 0.1 ms below the exact build's fastest run. The control build (`--fmad=true`
  alone, the same arithmetic as the exact one) moved as much as the fused one: on the A100's 39 MP photo it was
  the fastest of the three. Exactness costs no measurable speed on these cards either.
