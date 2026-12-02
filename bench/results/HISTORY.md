# Development history

How the library got to its current speed, step by step, as recorded when each step was made. Numbers are those measured at the time, on the machine of `docs/CLAIMS.md` (GTX 1070, Windows 10); later steps changed many of them. File names such as `step10_20261130/grid_*` or `round24_run.log` refer to raw logs and probe outputs kept outside this tree; the results the current claims rest on are the JSON files next to this one.

## Lossless JPEG 2000 decoding on the GPU, identical to OpenJPEG 2.5.4

*2026-11-29*

A first working version of exact-gpu-jpeg2000: the reversible
path (5/3 wavelet, RCT) decoded on an NVIDIA GPU with OpenJPEG's exact
samples, and everything else declined to OpenJPEG with a reason.

- Header parsing, geometry and packet order on the host (Python, NumPy),
  ported from OpenJPEG's tcd.c, j2k.c and pi.c.
- Tier-2 from t2.c, bio.c and tgt.c in one source: a native CPU helper
  (ctypes) and a GPU fallback kernel.
- Tier-1 generated mechanically from t1.c and mqc_inl.h, with lane-
  interleaved scratch and code-blocks sorted so warps run in lockstep.
- Inverse 5/3, RCT, DC shift and clamp batched across tiles.

On the 486-file corpus (conformance, non-regression, medical, satellite,
generated), 264 files decode on the GPU byte-identical to OpenJPEG, with
the native Tier-2 and with the GPU Tier-2; 0 differ; 222 are declined.

## Lossless path: gates passed, benchmark against OpenJPEG, Pillow, nvJPEG2000

*2026-11-29*

- Fixes from fuzzing (95,000 mutated files): bounds check on a truncated
  SOT marker, any parse error reported as a malformed file, files with an
  empty tile component declined (OpenJPEG fails on them), non-JPEG-2000
  input raises the reference error. Regression tests build their inputs
  by hand.
- self_check(): three built-in synthetic codestreams decoded once per
  process before the first GPU decode; device_report() shows the result,
  the Tier-2 route and the memory budget.
- Speed: Tier-2 and the gather on the CPU (native helper, pinned buffer),
  zero-copy tile data, geometry vectorised across tiles, the 5/3 and the
  final copy batched across tiles, Tier-1 register cap and lane sorting.
- bench/bench.py, bench/charts.py, bench/fuzz.py and results from
  2026-11-29.

Corpus gate: 272 of 272 GPU decodes identical to OpenJPEG on both Tier-2
routes, 0 different. Fuzz: 0 findings after the fixes.

## Lossy 9/7 on the GPU, exact to OpenJPEG; batches; shared-memory Tier-1

*2026-11-29*

- 9/7: dequantisation, inverse 9/7 and ICT with explicit round-to-nearest
  float operations in OpenJPEG's order (never fused; --fmad=false), DC
  shift with OpenJPEG's float-to-int rule. A sample of exactly 2^31 is
  declined (OpenJPEG's own result differs between Windows and Linux).
- Batches: prepare() and run() over merged tables; decode_gpu_batch()
  decodes many files in one GPU pass, retrying a group file by file if one
  sets an error bit. Host tables cached per layout.
- Tier-1 route per decode: shared memory (one thread per code-block, 16-bit
  coefficients where they fit) when the total coding passes are few, else
  the lane-interleaved global-memory kernel.
- Tier-2 route pinnable (EJ2K_TIER2) and reported by device_report().
- Parser mirrors OpenJPEG's PLT/TLM/PLM/CRG checks (found by fuzzing).
- Tests: float-to-int edges, an unfinished PLT; gate batch mode and a
  per-file comparison of the two Tier-2 routes.

Gates: 368 corpus files identical to OpenJPEG one at a time on both
Tier-2 routes and in batches of 16; 0 different; fuzzing clean.

## Routing and self-configuration; fuller self-check; benchmark tooling

*2026-11-29*

- decode() sends one small image to OpenJPEG on all CPU threads below a per-machine threshold (cpu_below,
  5/3 and 9/7 apart), measured once by configure() or in the background and kept in a settings file;
  defaults from this machine (3.1 M samples for 5/3, 0 for 9/7).
- The self-check now covers the 9/7 path (two new cases), both Tier-1 kernels and the batch path; an
  out-of-memory error during it no longer turns the GPU path off.
- device_report() says whether the loaded libopenjp2 is 2.5.4; a warning when it is not.
- decode_batch names the file OpenJPEG rejects; EJ2K_NVRTC_OPTS cannot switch on fused or fast math.
- Device tables cached per layout; native helper exports portable, build_native.sh for GCC/Clang.
- pyproject.toml (no licence field: undecided).
- Benchmarks: 64 different crops per size for throughput, a bits-per-pixel ladder, a routed decode()
  column, charts with an overlap check; reproduce.py checks the GPU route and a batch.

Gates (round 8, this commit): 1,028 files, 892 identical, 136 declined, 0 different, on the native and
GPU Tier-2 paths and in batches of 16; 30,000 fuzz cases, 0 findings.

## Fixes from an independent four-part audit; stronger gates and fuzzing

*2026-11-29*

Exactness:
- A tile whose later tile-part declares the part count (TNsot) is declined: OpenJPEG stops at that part.
- The 5/3 lifting flags any sum that leaves int32 (OpenJPEG's SIMD and C paths differ there): declined.
- JP2 boxes follow OpenJPEG's order rules; a 0xFF30-0xFF3F marker in a tile-part header, an empty POC,
  image coordinates of 2^30 or more and an oversized packet iterator are declined (OpenJPEG fails on them).
Robustness:
- Shared-memory Tier-1 sized from the largest code-block, global kernel when it would not fit in 48 KB.
- Chunk tables bounded by the tile data (a 97-byte file with 65,535 layers no longer allocates gigabytes);
  at most 16 million packets; a million tile components.
- GPU errors (out of memory, CUDA) and host MemoryError fall back to OpenJPEG; a batch group retries file by
  file; the budget counts Tier-1 slots per code-block, the data and the Tier-2 tables.
- CPU route keeps NumPy arrays when the upload fails (no GPU); damaged settings files are ignored and
  rewritten atomically; device tables synchronised before another stream can read them; self-check state
  robust (memory shortage retried, explicit failure turns the path off).
- Dead kernels removed (idwt53_rows_smem, idwt53_cols, finish_tile, t1_decode16 and EJ2K_T1_NARROW).
Evidence:
- Gate hash v2 covers the image box and component offsets; --expect fails on new declines; conditions
  recorded; --t1 forces a Tier-1 kernel. Fuzzer: full hash, --t1 global, --batch with a known-good neighbour.
- 40 settings re-encoded with the 9/7 (Y9-*), 37 more lossy fuzz seeds; regression tests for every finding.
- Wording: OpenJPEG runs in its default strict mode.

Gates (rounds 9 and 9c, this commit): 1,148 files with Tier-2 on the CPU helper and on the GPU, in batches,
and with each Tier-1 kernel forced: 0 different, 0 regressions; 40,000 fuzz cases in four modes, 0 findings.

## Batch groups formed from the memory free at the time; release benchmarks

*2026-11-29*

- decode_gpu_batch forms each group from the GPU memory free when it starts (earlier groups' outputs hold
  memory), and counts the Tier-1 slots and the pool allowance once per group, not once per file: the audit
  fix had sent later groups one file at a time (4 MP batches at half speed).
- bench.py: one result in memory at a time (the previous one is released before each timed run), CuPy's
  pool freed before each decoder, a fresh nvJPEG2000 handle per file (its buffers had pushed a 121 MP decode
  into Windows' paging of GPU memory); bench/first_call.py for cold-start costs.
- Release results (bench/results/release_20261129): single images, the satellite set again with the bench
  fix, batches of 64 different crops, stage times, first-call costs, reproduce.py.

Gates (round 9d, this commit): tests pass; batches of 16 over 1,148 files and of 64 over the 893 generated
files, 0 different, 0 regressions; 10,000 batch fuzz cases with Tier-2 on the GPU, 0 findings.

## README, white paper, getting started, reference; charts from the release run

*2026-11-29*

- README in exact-gpu-jpeg's style: the claim, the evidence (1,148 files: 1,012 identical on the GPU in five
  modes, 53 declined, 83 rejected by OpenJPEG too, none different; more than 255,000 fuzz cases; the audit),
  measured comparisons with OpenJPEG on 1 and 8 threads, Pillow and nvJPEG2000, and where it loses.
- docs/white-paper.md: design, the 9/7 argument, evidence, performance with stage times, cold starts,
  limitations, reproducing, prior work.
- docs/getting-started.md (libopenjp2 2.5.4, the native helper on Windows, Linux and macOS) and
  docs/reference.md.
- Nine charts (bench/charts.py) to the chart rules, checked for overlapping and clipped text; labels taken
  from the run's own machine record.
- pyproject.toml without a licence field (not decided).

## Predicted routing for one image; like-for-like nvJPEG2000 batches; auto route charts

*2026-11-29*

- decode() predicts, for each image, whether the GPU, OpenJPEG on all CPU threads or OpenJPEG on one thread is
  fastest: the time ratios come from the three nearest of about fifty examples measured once per machine
  (synthetic smooth and noisy RGB and 16-bit gray, 0.06 to 4 MP, some tiled, lossless and lossy at two rates),
  placed by compressed size, samples, size per code-block and tiles; the GPU only when predicted at least
  15% faster; larger than every example: at most the largest examples' GPU/CPU ratio. The development
  machine's examples ship as defaults. cpu_below / EJ2K_CPU_BELOW still pin a plain threshold.
  On the 117 benchmark files: GPU chosen when OpenJPEG was faster on 6, by 0.2 to 15 ms.
- nvJPEG2000 measured like for like in batches (2 and 4 decoders on parallel streams, in its own process:
  its destroyed decoders left GPU memory behind that paged this library's later batches), and on the lossy
  conformance files (identical on 1 of 13, different on 3, parse failure on 9).
- Charts and docs: the auto route as the main bar; nvJPEG2000 at its fastest in the batch charts; near-ties
  read "about equal".

Results: bench/results/release2_20261129. Tests pass (API with the routing test, audit regressions).

## Tier-1: a third kernel, one code-block per warp; routing learns tiny code-blocks

*2026-11-29*

- Tier-1 is now chosen per decode among three kernels compiled from the same generated code: shared memory
  (at most 3,000 coding passes in all), one code-block per warp (up to 1,700 code-blocks lossless, 16,000
  lossy), and 32 code-blocks per warp interleaved (the rest). One code-block per warp takes the lanes of a warp
  off each other's MQ branches and keeps many more warps in flight. Thresholds from a grid over sizes, bit
  depths and rates (tools/t1grid.sh); EJ2K_T1_SMEM_PASSES / EJ2K_T1_WPB_MAX_CB pin them. Caching the arrays
  (local memory, L1 for global loads) was tried and gained nothing.
  Single images, GPU route, before -> after: 1 MP lossless 98 -> 64 ms, 4 MP lossy 64 -> 52, 8 MP lossy
  132 -> 89, 3.4 MP 16-bit gray 201 -> 113, 3.6 MP radiograph 184 -> 123, 14 MP lossy mammogram 143 -> 124.
- Self-check, gate (--t1 wpb) and fuzzer (--t1 wpb) cover the new kernel.
- Routing examples: two with 4x4 code-blocks (OpenJPEG's thread pool is slow on them), re-measured and
  shipped as defaults (version 5); invalid defaults are ignored. The 100-tile Sentinel-2 60 m band now goes
  to the GPU (857 -> 98 ms); on the 117 benchmark files auto is within 0.5% of the fastest route.
- Docs and charts from bench/results/release3_20261129.

Gates (round 11, this code): 1,148 files, 0 different and 0 regressions in seven modes (native twice, GPU
Tier-2, batches, each Tier-1 kernel forced); 50,000 fuzz cases in five modes, 0 findings.

## MIT licence

*2026-11-29*

LICENSE (MIT, copyright Luke Riley); pyproject.toml sets license = "MIT" and ships
LICENSE plus licenses/ (OpenJPEG's BSD 2-clause notice for the ported code) in the
dist-info; the README's licence section says so. Needs setuptools 77 for PEP 639.

## README: exactness first, a "Why use this" section, the measured cost of exactness

*2026-11-29*

The README now opens with a short "Why use this" (OpenJPEG's exact samples, where nvJPEG2000
is faster and where it differs or cannot parse, who needs identical output, when nvJPEG2000 is
the better choice) and the exactness chart before the speed chart; the sections after it get
headings. The cost of exactness, measured: bench/fmad_cost.py times throwaway builds that allow
multiply-add contraction in the 9/7 (never shipped); within 1% of the exact build on 4, 16 and
39 MP lossy images, no faster, samples then off by one (bench/results/step4_20261129).

## Step 4: faster 9/7 wavelet, colour and Tier-1 for large lossy files; narrow output types

*2026-11-29*

- 9/7 columns lifted in 32 x 64 shared-memory tiles with a 4-row halo (same operations,
  operands and order as opj_v8dwt_decode), then copied back; EJ2K_DWT97_COLS=lines keeps
  the earlier kernel. DWT at 39 MP lossy: 65 -> 25 ms (CUPTI).
- Colour step launched over compact ranges (no threads for MCT components 1 and 2 or the
  other kernel's tile components); output buffers not zero-filled when the tile components
  cover them. 39 MP: 15 -> 7 ms.
- Tier-1: the warp clears the scratch and writes the output in the one-per-warp kernel; a
  new kernel with eight code-blocks per warp for lossy decodes above 9,000 code-blocks
  (39 MP lossy Tier-1: 167 -> 141 ms). Four kernels; self-check runs all four.
- Narrow output types: uint8/int8 up to 8 bits, uint16/int16 up to 16, int32 above;
  dtype="int32" keeps int32; to_host=True returns NumPy (CPU route skips the upload).
- Routing data version 6, examples re-measured (release4). bench.py adds end-to-end
  times (result in host memory) for both GPU decoders.
- Tools: bench/cupti_trace.py (kernel timeline via CUPTI, timing only),
  bench/stage_profile.py, bench/fmad_cost.py (the cost of exactness: none measurable).
- Docs: README speed numbers, end-to-end table, white paper 2.1, 2.3, 4.x from release4
  and the step 4 traces; reference: output types, EJ2K_DWT97_COLS.

Gates (round 12): tests; 1,148 files in 9 modes (native twice, GPU Tier-2, batches,
each Tier-1 kernel forced, old DWT kernel), 0 failures, 0 regressions; 60,000 fuzz
cases in 6 modes, 0 findings.

## Never start CUDA when every GPU is hidden; test runners report every failure

*2026-11-29*

The one exit 1 of test_audit_regressions (2026-11-29): its no-GPU subprocess
(CUDA_VISIBLE_DEVICES=-1) still started CUDA (the device check, the CPU route's
upload). With NVIDIA's Windows driver 560.94 a CUDA start that fails for want of a
device leaves a driver thread that crashes the process (access violation) a moment
later whenever another process holds most of the GPU's memory: 10 of 10 with 300 or
1,000 MB free, also with no OpenJPEG or library code after the failed start; none
without that pressure (250 runs of the test, 40 rounds of every test file).

- _no_cuda_device(): CUDA_VISIBLE_DEVICES hiding every GPU (empty, or a first entry
  such as -1), or a CUDA call that already reported no device; then the GPU check, the
  CPU route's upload and the routing machine key never touch CUDA (CuPy not imported).
- test_cpu_route_without_a_gpu: also decode_batch, device_report() and a settings
  file; asserts CuPy is never imported; reports exit code, stdout and stderr. Fails on
  the previous code; with the fix 10 of 10 pass under the memory pressure that crashed
  the previous code 10 of 10.
- Test runners run every test and print each failure's name and traceback.

Round 13 (full logs, nothing filtered): tests; 1,148 files in 9 modes, 0 failures,
0 regressions; 60,000 fuzz cases in 6 modes, 0 findings.

## Step 5: compact Tier-1 pass code (the instruction cache, not memory, was the limit)

*2026-11-30*

Measured with the SM cycle counter: a bare MQ decision takes 210-227 cycles; inside the
kernel it took ~820 with two warps resident and 1,900-3,500 under full load. Memory was
not the difference (the all-shared-memory kernel cost the same as global memory with two
warps; a flags window in shared memory was mixed). Compiling out OpenJPEG's 64x64 pass
copies changed nothing with two warps but cut Tier-1 by 19-32% under load: the warps
thrash the instruction cache of a very large kernel.

- tools/gen_t1_cuda.py emits a compact form of the passes besides OpenJPEG's: the generic
  copies only, and the four steps of a stripe column as a loop over the row (same steps,
  arguments and order). The one-per-warp kernel's PTX: 24,938 -> 8,519 lines.
- Kernels built with T1_OPENJPEG_COPIES keep OpenJPEG's form: a second shared-memory
  kernel ("shared_opj") for decodes of at most 72 code-blocks, where it is 11-14% faster.
- Routing re-measured: one-per-warp up to 1,500 code-blocks lossless / 16,000 lossy;
  eight-per-warp for lossy above that and for lossless up to 80,000 coding passes;
  32-per-warp above. Routing data version 7, examples re-measured.

Tier-1 kernel, best kernel per file (CUDA events): 1 MP lossless 58.5 -> 26.1 ms,
4 MP lossy 36.1 -> 20.9, 39 MP lossy 142.7 -> 75.2, 39 MP lossless 301.5 -> 175.6.
Whole files, GPU route (release 5 against release 4): median 0.66x, 39 MP lossy
186.6 -> 119.7 ms (nvJPEG2000 130.8), 1 MP lossless 63.3 -> 29.0 (nvJPEG2000 29.6).

Gates, round 15: 1,148 files in 10 modes (every Tier-1 kernel, both shared-memory forms),
0 failures, 0 regressions; 8 comparisons, 0 different; fuzzing 70,000 cases in 7 modes,
0 findings; all tests pass. Results: bench/results/step5_20261129, release5_20261129.

## Step 5b: MQ renormalisation as one non-inlined function (smaller Tier-1 code)

*2026-11-30*

OpenJPEG's renormalisation macro is expanded at every MQ decision site. tools/gen_t1_cuda.py
now routes it through one __noinline__ device function, ej_mqc_renormd: the macro's own body
applied to a local copy of the stream state, values in and out by value, so every decision
sees the same steps in the same order. Less code per kernel, which is what limits Tier-1
under load (step 5).

Whole files, GPU route, alternating A/B against e7df6fd (bench/results/step5_20261129,
renorm_* and r6reg_*): 4 MP lossy 27.7 -> 26.3 ms, 16 MP lossy 73.8 -> 67.5, 1 MP lossless
30.3 -> 28.5, 39 MP lossless 254.5 -> 236; CT1_J2KR 15.3 -> 14.5, RG2_J2KR 36.2 -> 34.6.
Medical sets in bench.py, both builds alternating (medab_*): median 0.957x over 40 files.

Release 6 (bench/results/release6_20261130), GPU route, release 5 -> release 6 (nvJPEG2000):
1 MP lossy 13.4 -> 13.3 (12.5); 4 MP lossy 26.7 -> 25.1 (22.2); 16 MP lossy 70.1 -> 69.0
(64.3); 39 MP lossy 119.7 -> 114.1 (130.7); 1 MP lossless 29.0 -> 27.1 (29.7); 4 MP lossless
67.1 -> 63.4 (90.3); 16 MP lossless 142.4 -> 137.7 (311.3); 39 MP lossless 244.0 -> 224.4
(699.3). Median 0.963x of release 5 over 117 files; faster than nvJPEG2000 on 70.
Open: VL6_J2KI measured 15-49 ms inside bench.py with this build (12 ms with e7df6fd), but
12.0-12.6 ms for both builds in every isolated or sequenced reproduction (idle_probe,
seq_probe, seq_probe2).

Routing data version 8; examples re-measured by release 6's configure.

Gates, round 16: 1,148 files in 10 modes, 0 failures, 0 regressions; 8 comparisons,
0 different; fuzzing 70,000 cases in 7 modes, 0 findings; tests pass (test_api and
test_audit_regressions needed the version-8 defaults, written by release 6's configure,
and pass with them: round 16b).

## Step 6: 9/7 columns without the copy back

*2026-11-30*

The tiled 9/7 column pass writes each level to a second buffer (other tiles still read the
source rows), and idwt97_cols_back copied it back: 6.5 ms of a 25 ms DWT at 39 MP lossy.
Now the result stays there: the next level's rows (new idwt97_rows_ll, the same row body as
idwt97_rows_batch through one device function) read that level's low-low quarter from the
second buffer, and the finish reads the last level's result from it (_idwt returns the
buffer that holds it). Each sample sees the same operations in the same order; only where
it is stored changes. Used when every tile component is 9/7 with at least one level and
every row fits the shared-memory row kernel; otherwise copied back as before.
EJ2K_DWT97_COLS=copy forces the old tiled path; the corpus gate runs tiled, copy and lines.

A/B, alternating (bench/results/step6_20261130): 39 MP lossy 122.3 -> 115.6 ms (DWT 25.3 ->
18.8), 16 MP lossy 68.0 -> 65.0, 4 MP lossy 26.5 -> 25.6; identical on every file.

Release 7 (bench/results/release7_20261130), GPU route, release 6 -> 7 (nvJPEG2000): 1 MP
lossy 13.3 -> 13.0 (12.5); 4 MP lossy 25.1 -> 24.5 (22.2); 16 MP lossy 69.0 -> 60.9 (62.8);
39 MP lossy 114.1 -> 107.5 (129.8); lossless unchanged (5/3). Median 0.996x of release 6
over 117 files; faster than nvJPEG2000 on 71. Open: 0.0625 MP lossy took a steady 18.6 ms
per run in bench.py (5.3 in release 6); being probed. Other slower files show a falling
run series (GPU clocks rising after the CPU decoders), now visible in bench.py's runs_ms.

bench.py records every run of the GPU route (runs_ms). Routing data version 9; examples
re-measured by release 7's configure, which ran before the tests.

Gates, round 17: 1,148 files in 11 modes (every Tier-1 kernel, DWT tiled / copy / lines),
0 failures, 0 regressions; 9 comparisons, 0 different; fuzzing 70,000 cases in 7 modes,
0 findings; all tests pass. Also in step6_20261130/step7_trial: the step 7 trial (GPU gather with the
tile data uploaded during the CPU Tier-2), not kept: -8 ms at 39 MP lossless, +1.0-1.4 ms
on every small file.

## Step 8: 5/3 columns in one pass, no copy back

*2026-11-30*

idwt53_cols_batch walked each column three times (low samples, then high samples reading the
lows back from the second buffer, then a copy back): 21.7 ms of a 31 ms 5/3 DWT at 39 MP
lossless. The new idwt53_cols_tmp walks its column once: each low sample as soon as its
operands are read, each high sample as soon as its two low neighbours exist, the same
integer operations on the same operands as ej_idwt53_line, written to the second buffer.
The 5/3 rows (new idwt53_rows_ll, one row body with idwt53_rows_batch) read the previous
level's low-low quarter from there, as the 9/7 rows already do, so the no-copy-back plan
now covers every tile component with at least one level (5/3, 9/7 or mixed) when rows fit
the shared-memory row kernels. EJ2K_DWT97_COLS=copy keeps the earlier kernels and copy back.

A/B, alternating (bench/results/step8_20261130): 39 MP lossless 231.9 -> 218.0 ms (DWT
30.3 -> 16.2), 16 MP lossless 139.4 -> 134.2, 4 MP lossless 65.4 -> 63.1, 1 MP lossless
28.6 -> 27.15, MG1_J2KR 105.9 -> 100.0, 39 MP gray16 228.7 -> 222.9; identical everywhere.

Release 8 (bench/results/release8_20261130), GPU route, release 7 -> 8 (nvJPEG2000):
1 MP lossless 27.1 -> 26.3 (29.5); 4 MP lossless 63.4 -> 61.5 (90.0); 16 MP lossless
137.5 -> 132.3 (309.5); 39 MP lossless 224.3 -> 210.8 (696.1); lossy unchanged (1 MP 13.0,
4 MP 24.6, 16 MP 61.0, 39 MP 107.5). Median 0.985x of release 7 over 117 files; faster than
nvJPEG2000 on 76. Two small files are slow only inside bench.py: VL6_J2KI ran 48.5 ms four
times then 14.5 (runs_ms); 0.0625 MP lossy a steady 18.6 (5.5-6.8 in every probe of both
builds, tiny_probe in step6_20261130). Both about 3.3x: probably a low GPU clock state after
the CPU decoders of the previous file; not yet confirmed.

Also in step8_20261130: step9_trial (32-bit division in the finish: no change, not kept)
and tail_probe (Tier-1 at 1-4 MP is bound by its longest code-block).

Routing data version 10; examples re-measured by release 8's configure, before the tests.
Gates, round 18 (starts with tools/check_route_defaults.py): 1,148 files in 11 modes,
0 failures, 0 regressions; 9 comparisons, 0 different; fuzzing 70,000 cases in 7 modes,
0 findings; all tests pass.

## Step 10: Tier-1 code-block queue, re-tuned routes, bench clock warm-up

*2026-11-30*

Tier-1 at 1-4 MP is bound by its longest code-block (about 90% of the
one-per-warp kernel's time, step 8 tail probe). The one-per-warp kernel now
takes code-blocks from a queue (an atomic counter; each warp starts on its
own block, longest first, then takes the next one not yet taken) instead of
a fixed stride. Which warp decodes a block changes nothing in its samples.
T1_NO_QUEUE keeps the stride.

Routes re-tuned from a grid with the queue (median of 5 per kernel,
bench/results/step10_20261130/grid_*):
- lossy: shared_opj up to 600 code-blocks and 3,000 passes, then wpb up to
  16,000 code-blocks, then wpb8;
- lossless: shared up to 3,000 passes, wpb up to 40,000 passes and 2,400
  code-blocks, wpb8 up to 100,000 passes, then global.
The code-block limit for lossless wpb was added after release 9: a 4 MP
medical image (3,336 code-blocks, 39,453 passes) went to wpb at 81.6 ms
against 57.3 on wpb8 (route_probe1/2). Routing data version 12.

Whole-file A/B against 0a902de (ab10_*), all identical: MG1_J2KI -21%,
8 MP lossy -9.5%, 8 MP lossless -7.3%, XA1_J2KI -8.4%, VL6_J2KI -7.3%,
1/4/16 MP lossy -2.9/-2.8/-1.1%; 2 MP lossy +2.3% (the only loss).

bench.py: before each GPU decoder's timed runs (ours and nvJPEG2000 alike)
the GPU runs a plain kernel for at least 75 ms, then until NVML reports
P0-P2 and at least 95% of the maximum SM clock (cap 1 s). The SM clock,
P-state and warm-up length are stored with each GPU result (NVML through
ctypes on the driver's library). The low-clock cause of the bench oddities
is confirmed: without a warm-up MR1_J2KI ran at 670 MHz, 10.2 ms against
4.4 at 1,873 (nvJPEG2000 15.1 against 5.9). A fixed 75 ms was not enough
(release 9: 139-708 MHz after it), nor was 3/4 of the maximum (release 10:
28 of our decodes started at 1,506 MHz). Our decoder runs first after the
CPU decoders, so the drops hit it and not nvJPEG2000. In release 10b every
GPU timing started at 1,835 MHz or more; 0.0625 MP lossy reads 5.0 ms (18.6
in release 8) and VL6_J2KI 11.1 (48.4).

Release 10b (bench/results/release10b_20261130, same code and routing
data as release 10): 117/117 identical, faster than nvJPEG2000 on 85,
median 0.992x of release 8, no file slower than release 8 by more than 5%.

Gates, round 20 (bench/results/step10_20261130/round20_run.log): all tests,
11 gate modes over 1,148 files with 0 failures, 9 comparisons with 0
different, 7 fuzz runs with 0 findings; the only warnings are CuPy's
CUDA_PATH note. The release configure (routing data v12) ran before the
tests.

## Step 11: lossy Tier-1 head on the shared-memory kernel, second stream

*2026-11-30*

On the one-code-block-per-warp kernel a lossy decode of 1-8 MP waits on its
few largest code-blocks: one lane decodes each, slowed by the other warps on
its multiprocessor, and the same block takes about 1.5 times as long as on
the shared-memory kernel. When the largest code-block holds at least 3 times
the compressed bytes per warp slot (all bytes / 960), the 8 code-blocks with
the most bytes (4 above 2,000 code-blocks) go to the shared-memory kernel
(OpenJPEG-copies build) on a second non-blocking stream, launched first,
while the one-per-warp kernel decodes the rest; the current stream waits on
the head's event. Which kernel decodes a block changes nothing in its
samples. Only for automatically chosen routes with Tier-2 on the CPU (the
per-block byte counts come from it). EJ2K_T1_SPLIT_TAIL and
EJ2K_T1_SPLIT_HEAD tune or switch it off. Routing data version 13.

Whole-file A/B against step 10 (bench/results/step11_20261130/ab11b_*,
stats11.log), 35 lossy files on this route, all identical: every file at or
above the threshold gained (RG3_J2KI -31.8%, RG2 -22.6%, RG1 -20.4%,
VL4_J2KI -20.3%, 1 MP 12.8 -> 11.1 ms, 4 MP 23.7 -> 20.7), every file below
it would not have (uniform high-rate 4 MP: +3.5 to +6% with the head; 16 MP
+0.3%), so the threshold leaves them alone. A reverse-order control
(ab11c_*) put the untouched files within 0.6%.

Release 11 (bench/results/release11_20261130) against release 10b: 117/117
identical, faster than nvJPEG2000 on 103 (85 before; nvJPEG2000's own times
moved by a median 0.3%), median 1.006x. The files that read 6-12% slower
(satellite B01, small medical images, several of them lossless and not on
this path) were drift between runs, not code: nvJPEG2000 slowed 2-8% on the
same files, and an ABBA re-run of step 10 against step 11 on all twelve
(ab11d_*, ab11e_*) put them between -5.8% and +1.7%.

Gates, round 21 (bench/results/step11_20261130/round21_run.log): the release
configure (routing data v13) ran first, the route defaults check matched v13,
all tests passed, 12 gate modes over 1,148 files with 0 failures (new: a
64-block head on every eligible lossy decode), 10 comparisons with 0
different, 8 fuzz runs with 0 findings (new: the same head mode). The only
warnings are CuPy's CUDA_PATH note and, in the bench, Pillow's decompression
bomb note on the 120 MP file (also in release 10b).

## Step 12: decode(to_host=True) into page-locked arrays from a pool

*2026-11-30*

decode(to_host=True) copied each component with .get() into a fresh NumPy
array: the driver stages the copy and every 4 KiB page of the new array
faults in, 2.4 GB/s on this PCIe x8 link where page-locked memory takes 6.0
(tools/dl_probe.py: 12/48/117 MB in 5.6/20.7/48.8 against 2.1/8.3/20.1 ms;
a fixed staging buffer copied out in chunks did not help). The copies now go
into page-locked NumPy arrays lent from a pool of our own (_decoder.to_host):
block sizes rounded up to four per octave, at most EJ2K_PINNED_MAX_MB lent
to arrays still held (a quarter of the RAM) and EJ2K_PINNED_CACHE_MB of
released blocks kept (a sixteenth, 128 to 2,048), plain .get() above those
or when page-locked memory runs out; EJ2K_PINNED=off turns it off.
device_report()["host_copies"] shows the limits and use. The GPU decode
itself is unchanged.

End to end against step 11 (ABBA, step12_20261130/host_*), all identical:
1 MP lossy 14.1 -> 12.1 ms, 4 MP lossy 27.3 -> 23.2, 16 MP lossy
87.8 -> 71.4, 39 MP lossy 174 -> 133, 4/16/39 MP lossless -6/-10/-13%.

bench.py copies nvJPEG2000's output to the host with the same code, so the
two end-to-end columns stay like for like. gate.py gains --to-host (every
file through that copy); test_api gains test_host_copies (its first run
failed on the test itself: the loop variable kept one array alive;
test_api_12a.log).

Release 12 (bench/results/release12_20261130) against release 11: 117/117
identical, faster than nvJPEG2000 on 104 (103 before), median 1.004x.
End to end: 16 MP lossy 80.5 -> 70.1 ms (nvJPEG2000 81.5 -> 71.4 with the
same copy), 39 MP lossy 158.0 -> 127.2 (179.8 -> 149.2). Two small lossy
files read slower in the release (0.5 MP 8.2 -> 9.2, 0.25 MP 6.6 -> 7.2,
noisy runs); alternating re-runs of step 11 and step 12 in both orders
(ab12_*, ab12r_*) put the five small files between -1.3% and +3.2%, the
largest on files of 4.8-6.9 ms, and the code a GPU decode runs is the same
in both (the step only adds functions decode_gpu does not call).

Gates, round 22 (step12_20261130/round22_run.log): all tests, 13 gate
modes over 1,148 files with 0 failures (new: --to-host), 11 comparisons
with 0 different, 8 fuzz runs with 0 findings; routing data v13 checked
first and unchanged; the only warnings are CuPy's CUDA_PATH note.

## Claims log and its checker

*2026-11-30*

docs/CLAIMS.md lists every number the project states about itself: the
value, what it is compared against, the machine, the release and the
result file, with one or two plain sentences on why. tools/doc_numbers.py
recomputes each value from its result file and fails when CLAIMS.md, or a
number tagged <!--claim:id--> in the README or docs, does not match.
Release 12: 8 claims, 0 mismatches. Claims still being checked (medical
series throughput, Sentinel-2 bands, the cost of exactness) are listed as
pending and used nowhere.

## Datasets: sources, licences and hashes; medical series bench

*2026-11-30*

docs/DATASETS.md describes every set the tests and benchmarks read: source,
licence, attribution text, file count and size, and how the locally made
files are made. bench/dataset_manifest.py writes bench/datasets.json: one
entry per file (3,657) with dataset, path, bytes, SHA-256, kind (downloaded,
extracted, made), source URL or maker, licence and whether it may count in
headline claims.

Licences as found: the imagecompression.info photos (every generated set)
allow redistribution and publication on four conditions (origin, altered
versions marked, no sale, notice kept); Sentinel-2 is free and open; the
TCIA series are CC BY 3.0 / 4.0. The DICOM WG04 samples and the
openjpeg-data non-regression files state no licence; the ITU-T T.803
conformance files fall under ITU's site terms (non-commercial use, no
redistribution). Those are tested and reported in tables of their own, and
never counted in a headline number.

docs/CLAIMS.md: every claim tagged with its dataset; the headline counts
move to the 77 images of the benchmark from open sources (release 12: 77/77
identical, faster than nvJPEG2000 on 75), with the 40 WG04 samples stated
beside them (40/40 identical, faster on 29). tools/doc_numbers.py computes
both; 10 claims, 0 mismatches.

Medical series: bench/make_medical.py encodes the three TCIA series
(133-slice CT, 900- and 192-slice MR) with opj_compress 2.5.4, lossless and
lossy; bench/nvj_series.py checks nvJPEG2000 on 1-16 threads with NVML
sampling, one slice alone, and where its time goes. Results in
bench/results/medical_20261130: the whole series per decode_batch call
decodes 736-4,441 slices/s against nvJPEG2000's best of 1-16 threads at
46.6-225.7 (10.9-62.6x); nvJPEG2000 gains 3-8% from 1 to 16 threads, its
time is GPU time (parse 0.01 ms, decode call 0.1 ms per slice), the clock
held 1,860 MHz and memory stayed under 2 GB. "ours" in nvj_series ran the
step 13 code, batch_bench the release 12 code; every slice of
every series identical to OpenJPEG.

## Step 13: native Tier-2 over tiles on all CPU threads, block setup in C

*2026-11-30*

A Sentinel-2 60 m band (1830 x 1830, 100 tiles of 192 x 192, 4 x 4
code-blocks: 210,454 blocks) took 98 ms, of which Tier-1 on the GPU was
3.3 ms; the rest was host work: 40 ms of native Tier-2 one tile after
another and about 35 ms of NumPy over per-block arrays (probe 13 stage
table, cProfile and timing marks in step13_20261130/).

- The native helper decodes the tiles of a multi-tile image on up to
  EJ2K_T2_THREADS threads (default: the CPU's). Tiles are independent; the
  error word and the chunk counter are updated atomically on the host, and
  each code-block's chunks stay a linked list in its tile's packet order,
  so the result is the same as one tile after another. Single-tile images
  keep the serial path.
- ej2k_cb_sizes: each block's gathered bytes, their offsets and its coding
  passes in one loop (was NumPy over ncb x segcap arrays).
- ej2k_t1_order: the Tier-1 launch order by four stable counting sorts,
  the permutation numpy.lexsort gave (equal on all 1,082 corpus files the
  GPU decodes, check_native.log, and in tests/test_native.py).
- Tables that depend only on the layout (block sizes, output offsets,
  segment starts, areas, flags, the lossless test) are kept with the
  layout's geometry, like the device tables already were.
- Native helper ABI 3. device_report() gains tier2_threads.

Identical to OpenJPEG on all 91 multi-tile corpus and Sentinel-2 files
(an identity log) and on 70 satellite and medical files
(identity.log). ABBA against step 12 (ab15_*): B01 97.9 -> 36.2 ms, T31TCJ
B01 123.6 -> 46.3, B05 249.4 -> 103.2, L2A SCL 195.5 -> 67.5; the general
and medical sample between -4% and +2.9% (NM1, 2 ms, noisy runs).

Release 13 (bench/results/release13_20261130) against release 12: 117/117
identical, faster than nvJPEG2000 on 108 (104), median 0.991x, no file
slower by more than 5%. B01 93.6 -> 33.9 ms (nvJPEG2000 83.8), B05
240.5 -> 104.2 (289.4), TCI 898.6 -> 532.4 (3,205.3).

Gates, round 23 (step13_20261130/round23_run.log): all tests incl. the new
tests/test_native.py, 14 gate modes over 1,148 files with 0 failures (new:
native Tier-2 on one thread), 12 comparisons with 0 different, 8 fuzz runs
with 0 findings; routing data v13 checked first and unchanged; the only
warnings are CuPy's CUDA_PATH note.

docs/CLAIMS.md moves to release 13 (15 claims, tools/doc_numbers.py: 0
mismatches), adding the Sentinel-2 60 m / 20 m bands and the medical series
throughput, now checked (bench/nvj_series.py).

## Step 14: lossless Tier-1 route limits by code-blocks and empty blocks

*2026-11-30*

A route grid of 47 lossless files on the one-per-warp, 8-per-warp and
32-per-warp (global) kernels (step14_20261130/routes_lossless.log) and their
per-block pass counts (passes_stats.log) showed two misses of the pass-count
rule:
- above 100,000 passes the global kernel won only for images of 6,930
  code-blocks or more; with about 2,800 blocks the 8-per-warp kernel was
  18-26% faster. Lossless decodes of up to EJ2K_T1_WPB8_LOSSLESS_MAX_CB
  (3,200) code-blocks now use it whatever their passes;
- the 16-bit "artificial" image (1,538 blocks, 17% of them without coding
  passes, 49,334 passes) was 13% faster on the one-per-warp kernel, while
  images of the same block count with no empty block were 14-21% slower
  there. The one-per-warp kernel now also takes lossless decodes of up to
  EJ2K_T1_WPB_SPARSE_MAX_PASSES (60,000) passes when at most
  EJ2K_T1_WPB_SPARSE_MAX_CB (1,300) blocks have any pass.
Only these three files of the grid change route. Routing data version 14
(release configure ran first). device_report() lists the two limits.

ABBA against step 13 (ab14_*): bridge 160.4 -> 130.1 ms, deer (16-bit RGB,
102,409 passes) 162 -> 120, gray16 artificial 88.1 -> 77.0; every other grid
file within noise; all identical.

Release 14 (bench/results/release14_20261130) against release 13: 117/117
identical, faster than nvJPEG2000 on 110 (108), median 0.998x. gray16
artificial 89.3 -> 77.3 (nvJPEG2000 79.5): the open set is now won 77/77;
gray16 bridge 160.2 -> 133.1, gray16 deer 161.5 -> 118.4. B05 read 104.2 ->
110.6 in the release; it takes none of the new branches, and alternating
re-runs of step 13 and step 14 in both orders (ab14b_*) put it at +0.1% (single runs from
103.8 to 117.6 ms in both), MG1_J2KI, SC1_J2KR, MR1_J2KR and B01 within 2%.

tests/data/tnsot_020.j2k is now made by tools/make_tnsot_test.py from a
synthetic pattern (no third-party content), recorded in tests/data/README.md
with its SHA-256; it hits the same case (declined; OpenJPEG's samples change
with the TNsot values).

Satellite check (bench/results/satellite_20261130, bench/nvj_check.py):
nvJPEG2000 takes 3.0-4.5 s on the 10980 x 10980 bands and TCI inside its
decode call with the GPU 99% busy, the SM clock at 1,860-1,885 MHz and under
1 GB of GPU memory in use; ours 213-518 ms. Claims added (CLAIMS.md, 18
claims, 0 mismatches; doc_numbers.py --write refreshes the values).
tools/public_check.py fails on tracked raw logs and local paths or names
(not yet passing; the cleanup is next).

Gates, round 24 (step14_20261130/round24_run.log): routing defaults v14
checked first; all tests; 14 gate modes over 1,148 files with 0 failures;
12 comparisons with 0 different; 8 fuzz runs with 0 findings; the only
warnings are CuPy's CUDA_PATH note.

## Public tree: results the claims cite, no raw logs, no local paths

*2026-11-30*

The tracked tree held 251 raw logs and 342 files with local paths. Now:
- bench/results keeps the JSON results the claims rest on: release 14
  (bench, batch, stage, CUPTI, and gates.json: the round 24 gate modes and
  every corpus file's status with its dataset tier), the medical series
  and the Sentinel-2 checks, including the whole-product batches
  (tile_batch.py: every band identical to OpenJPEG; decode_batch slower
  than band by band there, the next step's subject);
- bench/results/HISTORY.md records each step from
  its commit message; the raw logs and probe outputs are kept outside this tree;
- tools/sanitize_results.py rewrites result paths relative to the data
  root, the downloads folder or the repository;
- bench/corpus.py, nvjpeg2k.py, cupti_trace.py, dataset_manifest.py and
  tools/build_native.bat take their locations from environment settings,
  with repository-relative or installed-package defaults;
- tools/public_check.py: 97 tracked files, 0 raw logs, 0 local paths or
  names; tools/doc_numbers.py also checks that every bench/results path a
  doc links exists. The white paper and CLAIMS.md link HISTORY.md and the
  kept results; the README still links release-4 files and fails that
  check until it is rewritten (next).

## cupti_trace: CUPTI default is the library file, as before the tidy

*2026-11-30*

The tidy made the default a folder; the loader needs the library itself:
$EJ2K_CUPTI (the file), else cupti64_*.dll / libcupti.so* in the pip
wheel's folder, else the name.

## Step 15: decode_batch decodes files of many code-blocks on their own

*2026-11-30*

On whole Sentinel-2 products decode_batch took 1.7 to 3 times as long as
decoding the same bands one by one (tile_batch.py, every band identical).
Cause, measured (cProfile of one merged call on the L2A 60 m folder:
1,070 ms merged against 688 ms one by one): a merged batch builds a new
layout on every call, so nothing of the per-layout caching applies; merging
took 161 ms, its device tables 190 ms (uploaded afresh), the geometry tables
about 125 ms and one Tier-1 order over all files' blocks 116 ms. Merged, the
whole T31TCJ product also filled 8,074 of 8,192 MiB of GPU memory.

Files of at least EJ2K_BATCH_ALONE_CB (16,000) code-blocks are now decoded
on their own inside decode_batch; smaller files are merged as before (the
batch set's largest have 3,228 blocks, medical slices a few hundred).
Probe 19 (seconds per product, batch / band by band): threshold 0 (before)
T31TCJ 9.99 and 7.96 / 3.27, L2A 20 m 2.69 / 1.49, 60 m 1.02 / 0.54;
thresholds 4,000 and 16,000 equal band by band on all three; 64,000 lets the
10 m bands (29,671 blocks) merge again (5.98 s). Tuned on a GTX 1070; shown
in device_report(); documented in reference.md.

Release 15 (bench/results/release15_20261130) against release 14: 117/117
identical, median 1.000, faster than nvJPEG2000 on 107 (110); the three that
changed side (VL6_J2KR, RG3_J2KR, MG1_J2KI) are within 1-3% either way, and
B01 read 35.1 -> 43.8 in a noisy run (single runs 39-50 ms). Alternating
re-runs of step 14 and step 15 in both orders put the 11 files release 15
read slower or that changed side between -3.3% and +1.7%. Whole products in
the release (tile_batch.py, identity checked): T31TCJ 3.22 s (nvJPEG2000's
best of 1/2/4 threads 23.07, OpenJPEG on all threads 34.71), L2A 20 m 1.47
(3.00, 9.60), 60 m 0.51 (0.83, 1.34); batch_not_slower true on all three.

Gates, round 25: all tests; 15 gate modes over 1,148 files with 0 failures
(new: a batch gate with every file merged, EJ2K_BATCH_ALONE_CB=0, so the
merge path stays covered for large files); 13 comparisons with 0 different;
8 fuzz runs with 0 findings; the only warnings are CuPy's CUDA_PATH note.

Also: bench/tile_batch.py records batch_not_slower, decodes in chunks
(--chunk) and keeps no outputs while timing; bench/heritage_maps.py (large
single images one at a time, with a memory guard); tools/wg04_table.py
writes the table of the WG04 samples into the docs from a release, and
doc_numbers.py checks it; claims on release 15 (29 claims, the Sentinel-2
60 m / 20 m bands from the checked runs, whole products added);
docs/applications/satellite.md and medical.md drafted (38 tagged numbers,
all checked). The README still links release-4 results until it is
rewritten. Release 14's and the pre-fix batch results left the tree
(HISTORY.md records them).

## Digital libraries and archives: Library of Congress maps and an Internet Archive book

*2026-11-30*

A third benchmark set (sources, licences and hashes in docs/DATASETS.md):
- the 48 JP2 masters of the Library of Congress Free to Use set "Maps of
  Cities" (4 to 750 MP; no item has a rights advisory), size-checked;
- an Internet Archive book of 356 page images (about 1903, not in copyright
  in the US), checked against the Archive's MD5 and SHA-1.
Both were made by other encoders than OpenJPEG (the comment markers name
LuraWave and Kakadu), so they also test exactness on other encoders' files.
docs/DATASETS.md describes them; bench/datasets.json now lists 4,061 files.

Results (bench/results/heritage_20261130):
- maps (bench/heritage_maps.py): 46 of 48 decode on the GPU, all 46 equal
  to OpenJPEG; a 39 MP map 98.2 ms against 1,029.7 for OpenJPEG on 8
  threads. A 279 MP map (about 7.4 GB) and a 750 MP map (over 2^31
  samples) are decoded by OpenJPEG on the CPU: listed as a loss.
- nvJPEG2000 0.12.0 decoded 4 of the 48; its decode call returned status 3
  (NVJPEG2K_STATUS_BAD_JPEG) on the other 44, which are exactly the maps
  with SOP and EPH markers. On the corpus's own encodes of the open photos
  (bench/nvj_markers.py) it returned status 3 for 6 of 6 files with SOP and
  EPH and decoded 12 of 12 without; its documentation states no such limit,
  reported as an observation on that version. On a 100 MP map it decodes:
  216.6 ms ours against 1,748.3.
- book (tile_batch.py, 16 pages per decode_batch call): 356 of 356 pages
  equal to OpenJPEG; 55.6 pages/s against 26.0 for nvJPEG2000 (best of
  1/2/4 threads) and 9.2 for OpenJPEG on all threads.

docs/applications/heritage.md written (who uses JPEG 2000 there, what exact
output means, data and rights, results, where it loses, how to use it, what
is tested); CLAIMS.md gains 8 heritage claims (37 in all; 51 tagged numbers
in the docs, all checked).

## Step 15b: GPU memory budget settings, measured peak against the estimate

*2026-11-30*

The memory budget can now be pinned: EJ2K_GPU_BUDGET (share of the free GPU
memory one decode or batch group may plan for, default 0.8) and
EJ2K_GPU_MEMORY_MB (plan as if the card had this much memory, to run as a
smaller card would). device_report() shows both; EJ2K_DEBUG_BATCH prints each
batch group's size, estimate and budget. decode_batch now stores a declined
file's exception without its traceback: the kept frames held GPU buffers, and
after one product batch planned as a 2 GB card 1.66 GB stayed in use until a
garbage collection (31 MB, the layout cache, afterwards).

Measured peak (bench/mem_peak.py, CuPy pool; bench/results/memory_20261130)
against the estimate: at most 0.99 per file (the 10980 x 10980 TCI, 3,772 of
3,798 MB), 0.56 to 0.80 per batch call without a cap. For decodes of a few MB
the reading is a lower bound (the pool serves them from partly used blocks).
mem_peak.py first kept the previous file's prep alive while emptying the pool,
which read 0 MB for some files; fixed and all re-measured (probe 22).

As cards of 2 and 4 GB (probe 23, current code), every file identical:
book 356/356 (2 GB: groups of 5 pages, peak 948 MB per 16-page call; 4 GB:
groups of 16, 2,564 MB), CT 133/133, MR perfusion 900/900, T31TCJ 14/14 (5
and 1 bands to OpenJPEG), L2A 20 m 14/14. decode_batch not slower than one by
one on 9 of 10 runs; the exception: the L2A 20 m folder as a 2 GB card, 8.45 s
in one call against 1.46 s band by band, because the call holds all 14
results (60 MB each) and each band needs about 1.2 GB, so the last 3 go to
OpenJPEG. Decoding the large files largest first was tried (probe 24): 4 went
to OpenJPEG, not kept. Documented in satellite.md and reference.md.

Round 26 (tests, 17 gate modes over 1,148 files with two new ones planning as
a 2 GB card, native and batch: 1,007 identical, the 5 files over budget
declined to OpenJPEG; compares; fuzz): 0 failures. Release 16 against 15:
117/117 identical, median 0.998, no file slower by 5%; faster than nvJPEG2000
on 108 (107); WG04 31 of 40 (the lossy mammogram changed side). Whole
products: T31TCJ 3.24 / 22.72 / 34.48 s, L2A 20 m 1.45 / 2.98 / 9.51, 60 m
0.53 / 0.83 / 1.35 (ours / nvJPEG2000 / OpenJPEG). Claims now cite release 16.

## Step 15c: decode_batch(to_host=True) frees each result as it is done; README by field

*2026-11-30*

decode_batch(..., to_host=True) now copies each image to host memory as soon
as it is decoded (decode_gpu_batch(host=True)), so its GPU memory is free for
the files after it. Before, every result stayed in GPU memory until the call
returned and counted against the budget of the rest: planning as a 2 GB card
(EJ2K_GPU_MEMORY_MB=2048) the Sentinel-2 L2A 20 m folder sent its last 3 bands
to OpenJPEG and took 8.45 s in one call against 1.46 s band by band. With
to_host=True it now takes 1.59 s in one call (1.59 s band by band), all 14
bands on the GPU and identical (bench/results/memory_20261130/tohost_*).
Without to_host nothing changes. gate.py and tile_batch.py pass to_host
through (tile_batch.py --to-host).

A/B against step 15b, to_host on, no cap (probe 25, two reps, new / old, s):
L2A 20 m 1.658/1.591 and 1.582/1.588; 60 m 0.589/0.536 and 0.551/0.543;
T31TCJ 3.820/3.797 and 3.762/3.771; CT 0.196/0.198 and 0.198/0.197; MR perf
0.320/0.313 and 0.307/0.309; book 5.881/5.885 and 5.899/5.898 (rep 1 warm-up).

Round 27: tests; 19 gate modes x 1,148 files, 0 failures (new: batch with
results copied to host, and the same as a 2 GB card: 1,007 identical, 141
declined, as the other 2 GB modes; the 4 decline messages differ only in the
free-memory figure); every compare 0 different; fuzz 8 x 10,000, 0 findings.
Warnings as in round 26.

Release 17 against 16: 117/117 identical, median 0.997; one file slower by
more than 5% (sizes-lossy 0.125 MP, +7.9%). Alternating A/B of step 15b
against 15c (ABBA BAAB, 9 runs each): 0.125 MP lossy +0.5%, 0.5 MP lossless
+0.7%, 1 MP lossy -1.7%, NM1_J2KR +0.2%, VL6_J2KR -1.5%, B05 +3.4%; B05 again
over 16 alternating runs: -0.4%. Noise: single decodes do not run the changed
code. Faster than nvJPEG2000 on 108 of 117: open set 76/77 (the 0.5 MP
lossless crop is 0.9% behind; it was ahead in releases 15 and 16), WG04 32/40
(VL6_J2KR changed side). 39 MP: lossless 212.1 vs 695.3 ms, lossy 105.9 vs
129.5 ms. Products (ours / nvJPEG2000 best / OpenJPEG pool, s): T31TCJ
3.20 / 23.05 / 34.48, L2A 20 m 1.46 / 2.99 / 9.50, 60 m 0.52 / 0.84 / 1.35.
New in the release: batch_nvj.json (nvJPEG2000 on the batch sets) and the
satellite products with to_host.

README rewritten: what exact means and why it matters; main results on open
data (tools/readme_tables.py writes the 1/4/16/39 MP table and the table of
every file where another decoder is faster, both checked by doc_numbers); the
WG04 samples in their own section ("on the 40 public WG04 samples (licence
not stated) we win 32/40"); one section per field (satellite, medical,
libraries and archives) with tagged numbers and a link to its write-up; where
it loses; what "identical" covers; install, use, tested configuration,
credit. Every number tagged; doc_numbers: 39 claims, 77 tagged numbers,
0 mismatches (the 13 stale README links are gone). New claims nvj-exact-open
and nvj-exact-wg04.

Charts from release 17: Sentinel-2 products and medical series (new), log
size-axis companions of the speed-by-size charts, headline charts on open
data only (exactness on the open set; 16 MP crops in place of the WG04
mammogram). Font weight "bold" in place of "heavy" (DejaVu Sans has no heavy;
matplotlib used bold and warned; same image bytes).

public_check.py: in a PNG every chunk but the compressed pixels is checked,
and zTXt/iTXt text uncompressed; chance bytes in one chart's IDAT read as a
drive path. Tested: paths planted in tEXt, zTXt and iTXt are still found.

## Licences: OpenJPEG's per-file notices, kept in the generated Tier-1 source; SECURITY, packaging

*2026-12-01*

- licenses/OpenJPEG-file-notices.txt: the leading comment of each of the 16 OpenJPEG 2.5.4 source files the
  library ports from, verbatim from the release tarball (BSD-2 clause 1 asks that each holder's notice be kept).
- tools/gen_t1_cuda.py writes the notices of t1.c, t1.h, mqc.c, mqc.h and mqc_inl.h into the generated
  _t1_port.cuh; its body is unchanged (checked against the tarball).
- SECURITY.md: how to report a crash, a hang or a wrong decode.
- pyproject.toml: a test extra, keywords and classifiers.
- bench/kernel_attrs.py removed: it asked for kernels that no longer exist.

## Second audit fixes and routing v15: per-launch Tier-1 queue, OpenJPEG's JP2 and MCT rules, size limits first, measuring only when asked

*2026-12-01*

Fixes from the second audit's code review, each with a test or a gate:
- The queued (one code-block per warp) Tier-1 kernel took its next code-block from one counter shared by every
  launch, so decodes from several host threads at once could take each other's blocks. The counter is now a
  per-launch argument. bench/concurrency_gate.py (4 threads at once through decode(), the GPU route, that kernel
  forced and decode_batch, each result compared with OpenJPEG's, the routing measurement running alongside):
  the code before the fix gave 46 wrong results in 1,800 decodes, this code 0 in 1,800 with the measurement and
  0 in 1,800 without (round 28).
- JP2 header: boxes shorter than 8 bytes, a second ihdr, colour boxes after the first, a colr method 1 box too
  short, and a bpcc box whose length is not the component count are handled as OpenJPEG 2.5.4 does.
- A colour transform over components with different resolution counts is declined.
- Size limits (code-blocks, packets, progression positions) are checked from the headers before any table is
  built: a crafted file can no longer allocate first and fail later. On every corpus and download file (1,260)
  prepare() gives the same result as before and no bound is below the real count.
- An error part-way through a GPU decode waits for the GPU before its memory is released; MemoryError in batch
  preparation falls back like an out-of-memory error; a code-block table over 2^31 words is declined.
- Caches: the layout cache has a size limit (EJ2K_LAYOUT_CACHE_MB), device tables are dropped first when memory
  runs short, clear_caches() drops both; the pinned-memory lock is re-entrant.
- One GPU per process: the device current at the first GPU decode is recorded; a call while another device is
  current goes to OpenJPEG.
- Environment numbers are read in one place (_env.py) with a warning on a bad value; decode_cpu returns the narrow
  types; a list with cpu_below raises TypeError; the native Tier-2 helper caps its threads at the tile count and
  catches thread-creation failures.
- Source files derived from OpenJPEG point to licenses/OpenJPEG-file-notices.txt.

Round 28: the 6 test files pass; 19 gate modes over 1,148 files, 0 failures, 0 regressions; 8 fuzz runs of
10,000 cases, 0 findings.

Routing v15 (in the same commit: __init__.py and _decoder.py carry both sets of changes):
- The routing examples are measured only by configure() or with EJ2K_MEASURE=1; before, the first decode started
  a background measurement nobody asked for. device_report() says whether one is running.
- Version 15 of the examples adds five tiny images (from 300 samples; RGB and 16-bit gray), measured on the
  development machine: 25 lossless and 50 lossy examples. The GPU is taken when predicted faster than the CPU (the 15% margin sent
  more files to the slower route than it saved). Examples are rounded to 6 decimals: at 3 the tiny lossy
  examples' sizes became 0 and the whole model was rejected (a test now checks the shipped examples).
- The nearest-neighbour tables are cached per example set; predictions are unchanged (0 of 2,362 differ).
- bench/route_study.py: every route timed on each file against the route decode() chose. On 1,069 files outside
  the benchmark, files more than 5% slower than their best route: 155 before, 21 now; mean time over the best
  route 1.307 before, 1.012 now; worst case 16.41 times before, 2.51 now. On the 112 benchmark files: 3 before,
  2 now.

Docs that describe the code: docs/reference.md (configure(), clear_caches(), EJ2K_MEASURE, EJ2K_LAYOUT_CACHE_MB,
one GPU per process), docs/getting-started.md.

## What exactness costs: the shipped 9/7 against fused multiply-adds

*2026-12-01*

bench/fmad_cost.py builds the same source three ways (shipped; --fmad=true alone, a control with the same
arithmetic; --fmad=true with plain operators so NVRTC may fuse) and times them in alternating order, four runs of
nine decodes, under the exclusive lock (bench/results/fmad_20261201/fmad_cost.json, the release 17 source).
Lossy 39 MP photo: 109.9 ms shipped, 109 control, 109 fused; 4 MP crop: 20.8, 20.6, 20.5. The 16 MP and 1 MP
crops gave the same picture, the 9/7 kernels' summed time moved by under 1% on every file, and the fused build's
samples were off OpenJPEG's by up to one level.

bench/fmad_cost.py also passes module attributes other than kernels through, which the release 17 source it
was run on needs (it reset its shared Tier-1 queue counter with get_global).

## Bench: nvJPEG2000's other decode paths, its fastest way for whole products; equal run counts

*2026-12-01*

- bench/nvj_paths.py times nvJPEG2000 0.12.0 through nvjpeg2kDecode, nvjpeg2kDecodeImage with decode parameters,
  and nvjpeg2kDecodeTile tile by tile from 1 to 16 host threads (each with its own decode state and CUDA stream,
  writing into one image), and checks every path against OpenJPEG. On the multi-tile Sentinel-2 bands the
  tile-by-tile path on 16 threads (8 for B01) was its fastest, 1.2 to 1.7 times faster than nvjpeg2kDecode
  (release 19, 10 m band B02: 2,648 against 4,206 ms); on single-tile photos the paths were within 0.1% of nvjpeg2kDecode.
  Its samples were the same on every path.
- bench/tile_batch.py: --dir may repeat (a product in two folders); nvJPEG2000 is also timed decoding each band
  in turn tile by tile on 16 threads, and the fastest of its ways is compared.
- bench/nvjpeg2k.py parses from the caller's buffer: the input copy is no longer inside its timed decode.
- bench/bench.py: OpenJPEG gets the same seven timed runs as the GPU decoders (one when a decode takes over 2 s),
  and every run's time is recorded.
- bench/charts.py labels nvJPEG2000's product times as its fastest measured way.
- bench/stage_profile.py passes module attributes other than kernels through (get_global).
- bench/charts.py: a bar chart widens its linear axis until every label set after a bar ends inside it (the
  release 19 product chart put a note off the canvas, which the overlap check caught); the true-colour image's
  heading says 1,849 tiles (256 x 256), not 121.
- bench/bench.py docstring: seven runs for every decoder, the clock-check history without references to folders
  that are not in the repository; the --only-lossless flag, which did nothing, is gone. bench/corpus.py points
  to bench/sources.json and docs/DATASETS.md.

## Data from the original sources with hash checks; one command reproduces every result

*2026-12-01*

- bench/fetch_datasets.py: download (from the URLs in bench/sources.json, each archive checked by SHA-256 or,
  for TCIA, by every DICOM member's hash), unpack, make the derived files with OpenJPEG 2.5.4's encoder, and
  check every file against bench/datasets.json. --sets open|gates|all, --check, --reuse, --remake, --report.
- Determinism: making the 893 photo files and the 2,450 medical slices again gave the same SHA-256 for every
  file; fetching from local copies into empty folders gave all 4,061 files equal.
- bench/reproduce.py: fetch, survey, gate, concurrency, bench, satellite, medical, heritage, charts and claims in
  one command; run.json records the commit, the driver, the operating system, the GPU and the versions. The
  former reproduce.py (synthetic images only, no data needed) is bench/quick_check.py.
- docs/DATASETS.md: the fetch and reproduce steps, "public data" defined, the photographs' terms (free
  redistribution, not for sale), the 77 benchmark files described, full TCIA citations with licence links.

## Release 19: every claim re-measured on the audited code; docs refreshed, every number tagged and checked

*2026-12-01*

bench/results/release19_20261201: bench/reproduce.py on this machine (survey, gates, concurrency, bench,
satellite, medical, heritage, charts, claims; data checked by hash first), then the stage profile, CUPTI kernel
times and the smaller-card runs (EJ2K_GPU_MEMORY_MB 2048 and 4096). Routing examples: v15, nothing measured during
the run. The library source is that of the commits before this one (run.json: uncommitted_changes, as the run
came before the commits; src/ was not touched after it started). Raw logs are kept outside the tree; the JSON
paths are made relative by tools/sanitize_results.py. Also here: round 28's gate summary (gates_round28.json),
the concurrency gate on the code before the fix (concurrency_old_code.json, 46 of 1,800 wrong) and nvJPEG2000's
paths on the single-tile photos (nvj_paths_photos.json).

Results: 1,148 gate files, 1,012 identical, 136 declined to OpenJPEG (83 of them rejected by OpenJPEG itself),
0 different, in 19 modes; 80,000 fuzzed inputs, 0 findings; 1,080 decodes from four threads at once, 0 wrong.
decode() is faster than nvJPEG2000 (its fastest measured path on each file) on 75 of the 77 open benchmark files,
in a median 0.835 of its time; on the WG04 samples 31 of 40. Whole Sentinel-2 products: 3.27 s against 19.64 for
nvJPEG2000 and 35.54 for OpenJPEG (L1C T31TCJ); every product file identical (64 of 64).

Docs (the audit's documentation items):
- README and white paper: headline counts on the public decode(); a neutral line on lossy differences; the
  benchmark's 77 files described; limits (GPU memory with the smaller-card times, long lists, one GPU per
  process, tested only on a GTX 1070 and Windows); nvJPEG2000's kernels as totals only; the white paper's
  measurements from earlier steps marked as historical with the step named.
- Write-ups: the satellite one has all five products and nvJPEG2000's paths; the medical one OpenJPEG's lossy
  series and the WG04 table on decode(); the heritage one ranges instead of single ratios.
- docs/CLAIMS.md: release 19, 2026-12-01; a row for every claim (68), how nvJPEG2000 was called, equal run counts,
  nvJPEG2000 timed without the input copy.
- tools/doc_numbers.py: every measured number in the README, the white paper and the write-ups is tagged with the
  claim it shows, or sits in a generated table, or is marked historical; untagged numbers fail. 68 claims, 177
  tagged numbers, 0 mismatches. tools/readme_tables.py generates the main, losses, single, host, batch, stages,
  gates and memory tables, tools/wg04_table.py the WG04 table, from the release's JSON.
- Checked against the release while filling the numbers: the white paper no longer says why the 279 MP map's
  decode() took longer than OpenJPEG alone (not broken down); nvJPEG2000's memory on a 10 m band is "under 1 GB"
  (897 MiB peak); a new claim, route-per-file, says plainly that on these files routing changes little (decode()
  1.043 of the fastest route's time on average, always the GPU 1.054; the route study in the code commit is where
  routing matters).
- docs/images: the charts of this release.

## HISTORY.md through release 19

*2026-12-01*

tools/make_history.py regenerated bench/results/HISTORY.md from the commit messages, now through release 19.
Wording meant for the development history only (work names, approval notes, scratch folder names) is rewritten
by a list in the tool, and the introduction says the raw logs the entries cite are kept outside this tree.

## Code re-audit: decodes hold their GPU tables, the position walk is costed first, OpenJPEG's colr rules

*2026-12-01*

Fixes from the re-audit of 14d9cd2 (R1-R14), each with a test:
- R1. A decode keeps a reference to every cached GPU table it reads until it returns (_run). Before, the layout
  cache held them alone, so drop_device_tables() (the memory budget, from any thread) freed a table a queued or
  running Tier-1 kernel on another stream was still to read, and CuPy gave the block to the next allocation on the
  stream it came from. tests/test_audit_regressions.py makes it deterministic (tables uploaded on one stream, the
  decode queued behind a busy kernel on another, the cache dropped and same-size blocks zeroed by a kernel on the
  first): the code before this fix gave wrong samples in 3 of 3 runs, this code is exact in 3 of 3. The concurrency
  gate has a mode with one stream per thread while another thread keeps dropping the tables (--streams
  --drop-tables): round 29, 1,800 decodes, 0 wrong (the code before the fix also gave 0 there: its threads seldom
  share one layout at the same moment, which the test forces).
- R2. A position-driven progression (RPCL, PCRL, CPRL) whose packet order would take more than EJ2K_POS_WALK_MAX
  (4,194,304) steps to build in Python goes to OpenJPEG, costed from the header (_packets.walk_visits: positions on
  the precinct grid x components x resolutions) before anything is walked. walk_visits equals the visit() calls of
  the walk on all 35 corpus files with such a progression (largest 50,784); a walk step costs about 2 us. The
  reviewer's 2000 x 2000 many-component case is declined at once (test).
- R3. colr boxes as opj_jp2_read_colr: an ICC box (METH 2) with an empty profile is rejected (opj_calloc(1, 0)
  fails); only METH 1 and 2 count as the first colr, so a later box after METH 0 or 3 is still read and checked.
- R4. _layout_bytes iterates snapshots of the caches other threads add to (a test that fails on the old code with
  "dictionary changed size during iteration" passes now).
- R5. A cached layout-level decline is raised as a new exception each time, cached without its traceback.
- R6. Every environment number goes through _env.num (also EJ2K_T2_THREADS, the Tier-1 route limits,
  EJ2K_T1_SPLIT_HEAD at import, EJ2K_CPU_BELOW); nan and inf are rejected with one warning.
- R7, R10. _count_bound counts code-blocks and packets exactly as _geometry.build makes them (equal on 1,332 corpus,
  seed and download files; about 1 ms a file), summed per tile column and row. The limits become
  EJ2K_CODEBLOCKS_MAX (8,388,608) and EJ2K_PACKETS_MAX (4,194,304), what the loose bound in effect allowed before;
  the largest benchmark file has 1.42 million code-blocks.
- R8. A host MemoryError in a merged batch group retries each file alone. R9. The budget counts the segment tables
  the native path uploads (8 bytes per segment slot). R11. A settings file with a bad or infinite cpu1_max_samples
  or point value is ignored. R12. self_check() follows the one-GPU rule. R13. Pooled page-locked blocks are taken
  out with the collector paused. R14. to_host waits for copies already queued before raising.
- Comments no longer cite result folders that are not in the tree; the derived files point to OpenJPEG's notices
  (_codestream.py, _decoder.py, _t2_core.h, gen_t1_cuda.py). docs/reference.md: the limits, streams, self_check.

Round 29 (this code): the 6 test files pass; concurrency gate 1,800 decodes plain and 1,800 with streams and table
drops, 0 wrong; 300 fuzz cases with the worker warm-up, 0 findings. The full gate modes and fuzzing run in release 20.

## Reproduce every published result in one command; charts checked against the claims

*2026-12-01*

Docs re-audit B1, B2, S2, S3, S7 and NITs N1, N2, N6.

- bench/reproduce.py: the identity gates in all 19 modes with the mode pairs compared (gates_round.json), the
  fuzzing in eight modes (--fuzz-cases, 1,000 by default, 10,000 for a release), the concurrency gate also with one
  stream per thread while the cached GPU tables keep being dropped, nvJPEG2000's paths on five photos, the
  smaller-card runs (two products and the book), the memory measurement (memory.json), the stage profile and CUPTI,
  and the fmad cost, besides the stages it had. run.json records a source id (SHA-256 over the git blob ids of
  src/ and native/, --source-id), which survives a rewritten history. Only the concurrency gate on code before a
  fix needs a command of its own (the old source).
- bench/charts.py takes nvJPEG2000's time from tools/doc_numbers.py (its fastest measured path, marked on the bar)
  and OpenJPEG's faster mode for products and series, and writes values.json: every chart's bars and its PNG's
  SHA-256. tools/doc_numbers.py fails when a chart in docs/images is not the release's or a bar differs from the
  value the claims use. The stale decode-time chart (nvJPEG2000 by its slower call, the true-colour image as 121
  tiles) is what this catches.
- bench/fetch_datasets.py: --allow-lossy-differences makes a differing lossy encode a warning (named in the report)
  instead of a stop; tar extraction checks members by hand where Python lacks tarfile's data filter.
- nvJPEG2000 thread counts: tile by tile on 16, 24 and 32 threads for products and the book (tile_batch.py
  --nvj-tile-threads), up to 32 in nvj_paths, 2 to 16 decoders for batches (batch_bench.py --nvj-threads).
- bench/cupti_trace.py traces this library only (its nvJPEG2000 mode is removed); the unsourced statements that
  nvJPEG2000's handles leak memory are gone from batch_bench.py and stage_profile.py.
- bench/compare_tier2.py leaves the memory amounts a decline reason quotes out of the comparison.
- bench/fuzz.py: each worker compiles every kernel on the known-good seed before its first case is timed (after a
  source change CuPy compiles on first use, and a smoke run counted those 20 s compiles as hangs).
- tools/public_check.py walks the folder when it is not in a git repository; tools/make_history.py leaves the tree
  (its patterns named the private wording it removes); tools/doc_numbers.py and readme_tables.py read the release's
  own memory, fmad and photo-path results, add claims for the lossless and lossy medians, the near-tie wins, the
  2 GB card gate split, and look further back for a tag before a number.

## Docs re-audit: charts, OpenJPEG's faster mode, nvJPEG2000 wording, reproduction, release 19's source id

*2026-12-01*

Fixes from the documentation, claims and hygiene re-audit of 14d9cd2, still on release 19's results (release 20
re-measures everything with bench/reproduce.py next):
- B1. The charts are drawn again from release 19 with nvJPEG2000's fastest measured path (decode-time.png: B02 at
  2,648 ms tile by tile on 16 threads instead of 4,199 by nvjpeg2kDecode; the true-colour image has 1,849 tiles)
  and recorded in release19_20261201/charts/values.json, which doc_numbers checks the PNGs against.
- S1. release19_20261201/run.json gets the source id of the code it ran (89d4f9ed...; the same as commit caf21a1's
  src/ and native/), with how that is known (every source file last changed before the run started).
- S3. "nvJPEG2000 at its best" is gone; the docs say the fastest of the paths and thread counts measured, that
  every handle came from nvjpeg2kCreateSimple (default allocators and backend, others not tried), and that
  nvjpeg2k.h of 0.12.0 (build 58) declares no call for more than one image (S9).
- S4. Products use OpenJPEG's faster mode: T31TCJ 34.71 s (was 35.54), L2A 10 m 17.25 s (was 20.6), where
  OpenJPEG on all CPU threads is faster than nvJPEG2000's 19.74 s, which the satellite page now says.
- S5. "Being exact costs no measurable speed" becomes "forbidding fused multiply-adds costs no measurable speed";
  the other things exactness dictates were not timed apart.
- S6. The audits are described as Claude reviewer agents run apart from the sessions that wrote the code, not
  people.
- S7. The white paper's statement that nvJPEG2000's decoders keep GPU memory is replaced by why it runs in its own
  process.
- B2 wording. Each write-up and DATASETS.md say what bench/reproduce.py runs and that its download step has so far
  been run only from local copies of the sources.
- N3. The README gives the lossless and lossy medians (0.71, 0.895) and that 9 of the 75 wins are by under 5%.
  N4. The satellite page says "the seven bands timed one at a time and the five products". N6. pyproject.toml has
  project URLs and notes that only Python 3.12 has been run. N7. bench/results keeps only what the docs cite:
  releases 15 to 17 and the 2026-11-30 satellite, medical and heritage folders leave the tree (kept outside it).
  N8. The README gives the 2 GB card gate split. N10. getting-started.md runs the tests as scripts (pytest has not
  been run); CONTRIBUTING.md and CHANGELOG.md.

## Release 20: bench/reproduce.py in one run on commit 8592974; docs filled from it, the third audit described

*2026-12-01*

bench/results/release20_20261201 is the output of one command on the clean tree at 8592974 (run.json:
uncommitted_changes false, source id 0bcc0e29... over the 15 files under src/ and native/, equal to the commit's):
fetch check (every file equal to bench/datasets.json), survey, the gates in all 19 modes (1,148 files; 1,012
identical, 136 declined, every compared pair the same, 0 different; as a 2 GB card 1,007 / 141), fuzzing (8 runs of
10,000, 0 findings), the concurrency gate plain and with one stream per thread while the cached tables were released
386,564 times (1,080 decodes each, 0 wrong), every benchmark, the 2 and 4 GB card runs including the book, the
medical series, the heritage maps and book, the memory measurement, the stage profile, the cost of exactness on this
source and the charts; every stage returned 0. Logs and chart PNGs are kept outside the tree; local paths made
relative by tools/sanitize_results.py; the charts are copied to docs/images and checked by tools/doc_numbers.py.

Also in the folder: r1_old_vs_new.json, the R1 evidence from round 29 (the deterministic test 3 of 3 wrong on
14d9cd2's source, 0 of 3 on the fixed source; the streams gate on the old source, 1,800 decodes, 0 wrong).

Docs: every tagged number refilled from release 20 and the generated tables rewritten (doc_numbers: 76 claims,
205 tagged numbers, 0 mismatches). New claims: concurrency-streams, r1-old-new, heritage-book-2gb (the book planned
as a 2 GB card: 356 pages on the GPU, all identical, 48.4 pages per second), exact-cost-16mp and
exact-cost-16mp-spread. The white paper gets a section on the third audit and its appendix points at release 20 for
everything; CLAIMS.md is release 20's. The cost of exactness is now measured on this source: on the 16 MP crop the
fused build's median was lower (59.8 against 61.4 ms), within the shipped build's own runs (60 to 63.2 ms) and in
Tier-1, which fusing does not touch (9/7 kernels 10.02 against 9.95 ms), which the white paper and CLAIMS.md now say.
What moved against us: wg04 wins 30 of 40 (was 31), wins by under 5% 8 of 75 (was 9). The L2A 10 m sentence still
holds (OpenJPEG on all threads 17 s, nvJPEG2000 19.58 s). heritage.md's 2 GB book and reference.md's memory figures
(per file at most 99% of the estimate, 56-80% per batch, still true) now cite release 20. reproduce.py and
DATASETS.md list the two results that need an older source.

## Version 0.1.0: two small fixes, release 21 re-checks identity on its source, the reference build made explicit

*2026-12-02*

- device_report() said the default when EJ2K_T1_SPLIT_HEAD=0 (0 is falsy); it now says "never". self_check() as a
  process's first call ran the check twice (once in _gpu_available(), then again); it now runs it once. A test for
  each (47 tests, all passed under pytest).
- Version 0.1.0 (pyproject, __version__, CHANGELOG, README, white paper). run.json now also keeps source_lines, the
  "<path> <git blob id>" lines the source id hashes, so two runs' sources can be compared file by file.
- bench/results/release21_20261202: bench/reproduce.py --stages fetch,survey,gate,fuzz,concurrency --fuzz-cases 10000
  on the clean tree of 0.1.0's source (run.json: source id f22d9cce..., equal to the commit's), under the GPU lock,
  4,104 s, every stage rc 0. The same results as release 20: gates 1,148 files, 1,012 identical, 136 declined, every
  compared pair the same, 0 different (as a 2 GB card 1,007 / 141); fuzzing 8 runs of 10,000, 0 findings; the
  concurrency gate 1,080 decodes, 0 wrong, and with one stream per thread while the tables were released 249,879
  times, 1,080, 0 wrong. source_vs_release20.json: of the 15 source files, only src/exact_gpu_jpeg2000/__init__.py
  differs from release 20's. The times and the other results stay release 20's; CLAIMS.md has a section for
  release 21 (five new claims, all checked by tools/doc_numbers.py).
- The download step was run from the network (no --reuse, empty folders): every download matched its listed
  SHA-256 (the three TCIA zips, rebuilt by the NBIA API on request, member by member), and all 4,061 files were equal
  to bench/datasets.json afterwards.
- The reference is now stated as OpenJPEG 2.5.4 built without floating-point contraction: the MSVC x86-64 build
  holds no fused multiply-add instruction (dumpbin). The Mac port found that clang's default Release build on an
  Apple M4 (-ffp-contract=on, 92 fused multiply-adds) differs on 474 of the 1,148 gate files, all lossy, and that
  -ffp-contract=off matches on all of them; getting-started builds OpenJPEG with that flag.
