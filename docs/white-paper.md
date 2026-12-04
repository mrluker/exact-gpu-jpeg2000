# exact-gpu-jpeg2000: JPEG 2000 decoding on NVIDIA GPUs with OpenJPEG's exact samples

**Luke Riley** · December 2026 · version 0.1.0

---

## Abstract

JPEG 2000 stores medical images, satellite data, digital cinema and scanned archives, and in those fields the
decoded values are often measured, not just looked at. OpenJPEG is the open-source reference decoder; it is exact
but slow. NVIDIA's nvJPEG2000 is fast on the GPU, but on lossy files its samples differ from OpenJPEG's by up to one
level (both are valid decodes: the standard does not fix lossy output to the last bit). exact-gpu-jpeg2000 is a
Python/CuPy library for NVIDIA GPUs whose decoded samples equal OpenJPEG 2.5.4's, for lossless (5/3) and lossy (9/7)
files. Tier-1 is generated mechanically from OpenJPEG's C source; Tier-2 runs from one shared source on the CPU or
the GPU; the 9/7 path repeats OpenJPEG's float operations in the same order with one rounding each; anything not
reproduced is handed to OpenJPEG.

Evidence: a corpus of <!--claim:gates#1-->1148 files gated in <!--claim:gates#5-->19 modes
(<!--claim:gates#2-->1012 decoded identically on the GPU, <!--claim:gates#3-->136 declined to OpenJPEG,
<!--claim:gates#4-->0 different), <!--claim:fuzz#1-->80,000 fuzzed inputs per release with <!--claim:fuzz#2-->0
findings, <!--claim:concurrency#1-->1080 decodes from four threads at once with <!--claim:concurrency#2-->0 wrong (and
<!--claim:concurrency-streams#1-->1080 with one CUDA stream per thread while the cached GPU tables kept being released,
<!--claim:concurrency-streams#2-->0 wrong), three audits by AI reviewer agents (Claude, run apart from the sessions that wrote the code; not people) whose findings were
fixed, and a self-check on each GPU.

Speed, on one GTX 1070: of 77 benchmark files from public sources, `decode()` is faster than nvJPEG2000 on
<!--claim:won-open-->75/77 and takes a median <!--claim:median-vs-nvj-open-->0.833 of its time. A 39 MP lossless photo
decodes in <!--claim:photo-39mp-lossless#1-->210.1 ms, against <!--claim:photo-39mp-lossless#2-->676.4 ms for nvJPEG2000 and
<!--claim:photo-39mp-lossless#3-->2412.1 ms for OpenJPEG on eight threads; a whole Sentinel-2 product in
<!--claim:s2-product-t31tcj#1-->3.25 s, against <!--claim:s2-product-t31tcj#2-->19.27 s for nvJPEG2000's fastest measured
way and <!--claim:s2-product-t31tcj#3-->34.45 s for OpenJPEG on all CPU threads. nvJPEG2000 was called through
`nvjpeg2kDecode` and, on the multi-tile satellite files, also through `nvjpeg2kDecodeImage` and tile by tile on up
to 32 threads; the fastest of the paths and thread counts measured is reported. It loses on small images, where OpenJPEG on the CPU is as fast or faster
(`decode()` sends them there), and it needs more GPU memory than nvJPEG2000 (Section 5). Everything was measured on
one PC.

---

## 1. Why exact samples

A decoded JPEG 2000 image is often data: a radiologist's measurement, a satellite reflectance, a frame compared
against a reference. Two decoders that differ by one level give two different datasets. In this project's
benchmark, nvJPEG2000 gave OpenJPEG's samples on <!--claim:nvj-exact-open#1-->43/43 lossless files and
<!--claim:nvj-exact-open#2-->0/34 lossy ones from public sources (on the DICOM WG04 samples, whose licence is not
stated: <!--claim:nvj-exact-wg04#1-->20/20 and <!--claim:nvj-exact-wg04#2-->1/20), each lossy sample at most one level
away. Both are valid decodes; the standard does not fix lossy output to the last bit. One level is small, but it
changes checksums, test baselines and any analysis that compares values across machines.

exact-gpu-jpeg2000's samples equal OpenJPEG's, so decoding can move to the GPU without changing a result, and a
file the GPU path declines is decoded by OpenJPEG with nothing to tell the two routes apart.

**Definition.** For every file the GPU path decodes, the image box, each component's size, offset, subsampling,
precision and signedness, and every sample value equal what `opj_decode` of OpenJPEG 2.5.4 returns (its int32
samples; the library returns them in the narrowest type that holds them, or int32 on request), built without
floating-point contraction (the reference: MSVC for x86-64, whose build has no fused multiply-add instructions; with
GCC or Clang, `-ffp-contract=off`), with its default decoder parameters (all resolutions, all layers, strict mode). That is how MuPDF
and `opj_decompress` call it.

**Terms.** JPEG 2000 splits an image into **tiles**, each component of a tile into **resolutions** by a wavelet
transform (**5/3**: integer, reversible, lossless; **9/7**: floating point, lossy), each resolution into
**precincts** and **code-blocks** (usually 64×64 samples). **Tier-1** decodes each code-block's bit-planes with an
arithmetic coder (MQ); **Tier-2** reads the packet headers that say which code-blocks have how many bytes of which
quality **layer**. A **colour transform** (RCT for 5/3, ICT for 9/7) turns the first three components back into RGB.

---
## 2. Design

A JPEG 2000 decode has five stages. exact-gpu-jpeg2000 runs each one as OpenJPEG 2.5.4 does, in the same order of
operations, and puts each where it is fastest:

| stage | what it does | where it runs | how it stays exact |
|---|---|---|---|
| headers, geometry, packet order | main and tile headers; tile, resolution, precinct and code-block rectangles; the order of packets | host (Python and NumPy) | ported from `j2k.c`, `jp2.c`, `tcd.c` (`opj_tcd_init_tile`) and `pi.c`; anything handled in a way that is not reproduced declines the file |
| Tier-2 | packet headers: which code-blocks have data, how many coding passes, how many bytes | a native CPU helper (C++), or a GPU kernel when the helper is missing | one source file, `_t2_core.h`, ported line by line from `t2.c`, `bio.c` and `tgt.c` and compiled twice |
| Tier-1 | the EBCOT bit-plane passes and the MQ arithmetic decoder, per code-block | GPU, one thread per code-block | generated mechanically from `t1.c`, `t1_luts.h` and `mqc_inl.h` by `tools/gen_t1_cuda.py`: the passes are not edited by hand |
| inverse wavelet | 5/3 (integer) or 9/7 (float) per level, rows then columns | GPU: rows in shared memory; 9/7 columns in shared-memory tiles of 32 × 64 with a 4-row halo; 5/3 columns one thread per column in one pass; each level's result stays in a second buffer that the next level and the finish read | the 5/3 is integer arithmetic with C's rounding; the 9/7 uses one IEEE single-precision rounding per add or multiply, in OpenJPEG's order, never fused |
| colour and output | inverse RCT or ICT, DC shift, clamp, copy into the image (uint8 / int8 up to 8 bits, uint16 / int16 up to 16, int32 above, or int32 on request) | GPU, one thread per pixel of an MCT tile, else per sample | integer as in OpenJPEG; the 9/7 output rounds half to even, as SSE's `cvtss2si` does |

The measurements quoted in Sections 2.1 to 2.3 were taken while each piece was built. They are the record of why
it was built that way, each names its step in [`bench/results/HISTORY.md`](../bench/results/HISTORY.md), and later
steps changed other parts, so they are not current timings: Section 4 has those.

### 2.1 Tier-1 on the GPU

<!--historical:step 4-->In OpenJPEG on one thread, Tier-1 took 82 to 96% of the time of the five decode stages on
lossless files and 50 to 78% on lossy ones (step 4).<!--/historical--> Code-blocks are independent, so one GPU
thread decodes one code-block. Each thread's work is serial (the MQ decoder reads one bit decision at a time), so
the decoder's speed depends on keeping many code-blocks in flight, on each one's memory traffic, and on the lanes
of a warp not waiting for each other. The same generated code is compiled into five kernels, and each decode uses
the one that suits it:

- **32 code-blocks per warp, interleaved** (the most blocks in flight). Each code-block needs its coefficient and
  flag arrays (about 28 KB at 64×64). Laid out per thread, a warp's 32 accesses touch 32 cache lines; they are
  interleaved across the 32 lanes instead, so lanes at the same loop position read one line. In the generated code
  this is one pointer type that scales its index by 32; the passes do not change. Code-blocks are sorted by their
  number of passes, bit-planes and size before the launch, so the lanes run the same loops for as long as
  possible. Best for much deep coding work: lossless decodes with more than 100,000 coding passes in all (large
  images, 16-bit images, tiled satellite bands).
- **One code-block per warp** (lane 0 decodes, its arrays contiguous; the other 31 lanes clear the arrays and
  write the output). The 32 code-blocks of a warp branch differently in the MQ decoder, so lanes wait for each
  other; with one block per warp they do not, and many more warps are resident to hide memory latency. The
  code-blocks, sorted longest first, are handed out by a queue: each warp starts on its own and then takes the next
  one not yet taken, so the longest start first and no warp waits behind a fixed stride (which warp decodes a block
  changes nothing in its decode). Each launch has its own queue counter, so decodes from several threads at once do
  not share it (Section 3.5). <!--historical:step 8-->At 1–4 MP Tier-1 was bound by its longest code-block: on this
  kernel the longest block took about 90% of the kernel time (step 8).<!--/historical--> Best for lossy decodes of
  more than 600 code-blocks up to 16,000, and for lossless ones of 3,000 to 40,000 coding passes and at most 2,400
  code-blocks.
- **Eight code-blocks per warp** (groups of four lanes, the first decodes). Between the two: eight times the
  blocks in flight of the one-per-warp kernel, and a quarter of the divergence of 32 per warp. Best for lossy
  decodes above 16,000 code-blocks and for other lossless decodes up to 100,000 coding passes.
  <!--historical:step 4-->On the 39 MP lossy photo (29,862 code-blocks) its Tier-1 took 70 ms against 92 one per
  warp and 112 with 32 per warp; on a 4 MP lossless crop (45,951 passes) 55 against 80 ms one per warp (step
  4).<!--/historical-->
- **Shared memory, one thread per code-block** (the lowest latency per block, about seven blocks per
  multiprocessor). Best when the whole decode has few coding passes (at most 3,000). It is built twice: from the
  compact pass code below, and from OpenJPEG's own pass copies, which are faster when few blocks run so the
  instruction cache holds them: lossless decodes of at most 72 code-blocks and lossy decodes of at most 600.
  <!--historical:step 10-->On 512 × 512 16-bit medical images (70 code-blocks) the OpenJPEG-copies build was 11–14%
  faster; at 0.5 MP lossy (480 code-blocks) 5.9 against 6.8 ms (step 10).<!--/historical-->
- **Large files in a batch are decoded on their own.** `decode_batch` merges files into one decode so that their
  code-blocks share a Tier-1 launch, which is what makes series of small images fast. A file of many code-blocks
  gains nothing from that (it fills the GPU alone) and loses its layout's cached tables, pays the merge's host work
  and crowds GPU memory. Files of 16,000 code-blocks or more are decoded on their own inside the batch.
  <!--historical:step 15-->Merged, whole Sentinel-2 products had taken 1.7 to 3 times as long as band by band
  (step 15).<!--/historical-->
- **Lossless route limits by how the passes are spread.** A route grid of 47 lossless files (step 14) showed two
  misses of the pass-count rule: above 100,000 passes the 32-per-warp kernel won only for images of 6,930
  code-blocks or more, so the 8-per-warp kernel now takes any lossless decode of up to 3,200 blocks; and a 16-bit
  image with many empty code-blocks ran faster on the one-per-warp kernel, which now also takes lossless decodes of
  up to 60,000 passes when at most 1,300 blocks have any pass. <!--historical:step 14-->With about 2,800 blocks the
  8-per-warp kernel was 19-26% faster; the 16-bit image with 17% of its blocks empty was 13% faster on the
  one-per-warp kernel (step 14).<!--/historical-->
- **Host work on images of many small code-blocks.** A Sentinel-2 60 m band (1830 × 1830, 100 tiles of 192 × 192,
  4 × 4 code-blocks) has 210,454 code-blocks, so most of its decode was host work. The native helper now decodes
  the tiles of a multi-tile image on all CPU threads (tiles are independent; the error word and the chunk counter
  are updated atomically, and each code-block's chunks stay a linked list in packet order, so the result is the
  same), computes each block's gathered bytes, their offsets and its coding passes in one loop, and orders the
  blocks for Tier-1 by four stable counting sorts (the permutation `numpy.lexsort` gave, checked on every corpus
  file and in `tests/test_native.py`). Tables that depend only on the layout are kept with it.
  <!--historical:step 13-->The band's decode went from 98 ms (3.3 ms of it Tier-1) to 36 ms, the 20 m bands
  (473,344 code-blocks) from 249 to 103 ms (step 13).<!--/historical-->
- **Host copies into page-locked memory.** `decode(to_host=True)` used to copy each component with `.get()` into
  a fresh NumPy array; the driver then stages the copy and every 4 KiB page of the new array faults in. The arrays
  are now page-locked blocks lent from a pool and returned when the array is freed; blocks of similar size are
  reused, and limits on lent and kept memory fall back to `.get()`. The bench copies nvJPEG2000's output to the
  host with the same code. <!--historical:step 12-->The copy ran at 2.4 GB/s on PCIe x8 into fresh memory and 6.0
  into page-locked memory; 39 MP lossy end to end went from 174 to 133 ms (step 12).<!--/historical-->
- **Two kernels at once for lossy decodes with a long tail.** On the one-per-warp kernel a lossy decode of 1–8 MP
  waits on its few largest code-blocks. When the largest code-block holds at least three times the compressed bytes
  per warp slot (all bytes / 960), the 8 largest (4 above 2,000 code-blocks) go to the shared-memory kernel
  (OpenJPEG-copies build) on a second stream, launched first, while the one-per-warp kernel decodes the rest; the
  decode waits for both. Which kernel decodes a block changes nothing in its samples.
  <!--historical:step 11-->Over 35 lossy files on this route, every file above the threshold gained (1 MP 12.8 →
  11.1 ms, 4 MP 23.7 → 20.7, medical images 17–32%) and every file below it would not have (step
  11).<!--/historical-->
- **In every kernel**, tables and MQ states sit in shared memory, MQ states held as indices into them, with a
  register cap of 48.

**What limits Tier-1 is the size of the code, not its arithmetic or its memory.** The kernels were instrumented
with the SM's cycle counter (step 5):

<!--historical:step 5-->
- The bare MQ decoder took 210–227 cycles per decision on one thread. Inside the decoder, with only two warps on
  the GPU, a decision took about 820 cycles; with every warp resident, 1,900 to 3,500.
- Memory was not the difference. The all-shared-memory kernel (coefficients and flags in shared memory) took
  841–868 cycles per decision, the same as global memory with two warps; a three-row window of the flags in shared
  memory, filled by the warp's other lanes, was faster on some files and slower on others.
- Under load, the warps run different parts of a very large kernel: OpenJPEG's passes come in a 64×64 copy and a
  generic copy, each with or without vertically causal context, with the four steps of a stripe column unrolled and
  the MQ decoder inlined into each. Compiling the 64×64 copies out changed nothing with two warps resident, but
  under full load Tier-1 fell by 19–32%: the instruction cache was thrashing.

So the generator also emits a compact form of the passes (`tools/gen_t1_cuda.py`): the generic copies only, and
the four steps of a stripe column as a loop over the row, with the same arguments, steps and order. The
one-per-warp kernel's PTX fell from 24,938 to 8,519 lines. Tier-1 kernel time, the best kernel for each file before
and after (CUDA events):

| file | before | after |
|---|---|---|
| 1 MP lossy | 13.8 ms | 12.9 ms |
| 4 MP lossy | 36.1 ms | 20.9 ms |
| 16 MP lossy | 97.4 ms | 51.8 ms |
| 39 MP lossy | 142.7 ms | 75.2 ms |
| 1 MP lossless | 58.5 ms | 26.1 ms |
| 4 MP lossless | 110.9 ms | 59.0 ms |
| 16 MP lossless | 184.7 ms | 113.3 ms |
| 39 MP lossless | 301.5 ms | 175.6 ms |
<!--/historical-->

The thresholds come from timing the kernels over a grid of sizes, bit depths and compression rates (step 4), again
after the compact form (step 5), and again with the queue, median of five per kernel (step 10);
`EJ2K_T1_SMEM_PASSES`, `EJ2K_T1_SMEM_OPJ_MAX_CB`, `EJ2K_T1_SMEM_LOSSY_MAX_CB`, `EJ2K_T1_WPB_MAX_CB`,
`EJ2K_T1_WPB_LOSSLESS_MAX_CB`, `EJ2K_T1_WPB_MAX_PASSES` and `EJ2K_T1_WPB8_MAX_PASSES` pin them.

### 2.2 Tier-2 on the CPU

A packet's position in the stream depends on the lengths in every earlier packet header, so Tier-2 is serial
within a tile. A GPU thread is far slower than a CPU core at this branchy bit parsing:
<!--historical:the first release-->on one GPU thread per tile it took 777 ms for a 39 MP single-tile photo, against
10.7 ms for OpenJPEG on one CPU core.<!--/historical--> Tier-2 therefore runs in a native helper, `ej2k_t2`, built
from the same C source as the GPU kernel, on all CPU threads when the image has several tiles. The GPU kernel stays
as the fallback when the helper is not built, and the gate compares the two on every file of the corpus.
`device_report()` names the route in use and why, and `EJ2K_TIER2=gpu` pins the GPU kernel.

### 2.3 The 9/7 path, bit for bit

The 9/7 inverse wavelet and the ICT are float arithmetic, and float results depend on the order of operations,
on fused multiply-adds and on rounding. Before any GPU code was written, four checks showed that OpenJPEG 2.5.4's
lossy output on x86-64 is reproducible:

1. Its SSE2, AVX2 and plain C builds (MSVC, x86-64) give identical samples on all 486 files of the corpus at the time.
2. Its 9/7 has one order of operations in both its SSE and scalar paths: `w = w + ((l + r) * c)`, and
   `w = w + (l * (c + c))` at the edges, with the same constants. The ICT is the same in both.
3. A NumPy float32 model of the 9/7, the ICT and the DC shift, in that order and starting from OpenJPEG's own
   Tier-1 output, matched all 3,721 stage arrays of the 98 lossy files of the corpus at the time.
4. CUDA has the operations needed: `__fadd_rn`, `__fmul_rn` and `__fsub_rn` round once and are never fused, and
   NVRTC runs with `--fmad=false`.

Dequantisation multiplies by half the step size. OpenJPEG computes the step size in double on the host and
converts it to float; the library does the same. The final conversion to an integer rounds half to even
(`__float2int_rn`), as SSE's `cvtss2si` does. A NaN becomes the minimum value, a value above 2^31 the maximum and
one below -2^31 the minimum, as on x86-64. One value is platform-dependent in OpenJPEG itself: a sample of
exactly 2^31, which MSVC's 32-bit `long` turns into INT_MIN and Linux into 2^31. A file with such a sample is
declined to OpenJPEG.

**The column pass in tiles.** OpenJPEG lifts a whole column at a time. The GPU lifts tiles of 32 columns by 64 rows
in shared memory, each with 4 extra rows on both sides. Each lifting step updates one parity of the interleaved line
from its two neighbours, so a step is exact one row further in from a cut than the step before. After the four steps
the tile's own 64 rows are exact.

Each sample sees the same operations, operands and order as OpenJPEG's `opj_v8dwt_decode`:
- scaling by K or 2/K;
- then `w + ((l + r) * c)`;
- at the first row, `l` is row 1;
- at the last row, `w + (l * (c + c))`.

This is the same as OpenJPEG's per-band loop bounds. The first update of a band reads `X[other_start]`, which is
row 1 at row 0 and row `p - 1` at row 1, and a band's end-of-line update falls exactly on row `n - 1`. The result
goes to a second buffer, since other tiles still read the source rows. It is not copied back: the next level's row
pass reads that level's samples (its low-low quarter) from the second buffer, and the finish reads the last level's
from there. The 5/3 columns do the same: one thread walks its column once, computing each low sample as soon as its
operands are read and each high sample as soon as its two low neighbours exist (the same integer operations as
OpenJPEG's two loops), and writes the result to the second buffer. Only where a sample is stored changes, not its
operations or their order. This needs every tile component to have at least one level and every row to fit the
shared-memory row kernels; otherwise the result is copied back after each level, as before (`EJ2K_DWT97_COLS=copy`
forces that). `EJ2K_DWT97_COLS=lines` keeps the earlier one-thread-per-column kernel, and the gate runs all three.
<!--historical:steps 6 and 8-->At 39 MP lossless the one-pass 5/3 columns took the 5/3 wavelet from 30.3 to 16.2 ms
(step 8); at 39 MP lossy the copy back had been 6.5 ms of a 25 ms wavelet (step 6).<!--/historical-->

**What forbidding fused multiply-adds costs: nothing measurable.** The obvious worry is that forbidding them slows
the 9/7 down. (The other things exactness dictates, OpenJPEG's order of operations and the declines, were not timed
apart.) `bench/fmad_cost.py` builds the same source three ways and times each on the same files and GPU under the
exclusive lock, in alternating order (four runs of nine decodes each):
- the shipped build;
- `--fmad=true` alone, a control: the explicit `__fadd_rn`, `__fmul_rn` and `__fsub_rn` intrinsics still forbid
  contraction, so its arithmetic is the shipped build's;
- `--fmad=true` with those intrinsics replaced by plain `+`, `-` and `*`, so NVRTC is free to fuse them.

Neither throwaway build is shipped or kept in the repository.

| lossy RGB file, ms | shipped (exact) | control | multiply-adds fused | its samples |
|---|---|---|---|---|
| 39 MP photo | <!--claim:exact-cost-39mp#1-->109 | <!--claim:exact-cost-39mp#2-->109 | <!--claim:exact-cost-39mp#3-->108.8 | off by up to 1 |
| 4 MP crop | <!--claim:exact-cost-4mp#1-->20.5 | <!--claim:exact-cost-4mp#2-->20.6 | <!--claim:exact-cost-4mp#3-->20.6 | off by up to 1 |
| 16 MP crop | <!--claim:exact-cost-16mp#1-->61.4 | <!--claim:exact-cost-16mp#2-->61.2 | <!--claim:exact-cost-16mp#3-->59.8 | off by up to 1 |

- On the 39 MP photo and the 4 MP crop, fusing moved the decode time no more than the control build moved it; the
  1 MP crop gave the same picture. On the 16 MP crop the fused build's median was lower, but the shipped build's own
  four runs ranged from <!--claim:exact-cost-16mp-spread#1-->60 to <!--claim:exact-cost-16mp-spread#2-->63.2 ms and the
  difference was in Tier-1, which fusing does not touch: the 9/7 kernels took
  <!--claim:exact-cost-16mp-spread#3-->10.02 ms in the shipped build and <!--claim:exact-cost-16mp-spread#4-->9.95 ms fused
  (`bench/results/release20_20261201/fmad_cost.json`, this release's source).
- The summed time of the 9/7 kernels barely changed on any file: they wait on memory, not on arithmetic.
- With multiply-adds fused, the samples were no longer OpenJPEG's: they differed by up to one level, as
  nvJPEG2000's do.

### 2.4 Declines and the CPU route

Every case OpenJPEG treats specially in a way that changes its output either is reproduced or makes the GPU path
decline the file, and the file is then decoded by OpenJPEG itself. The header parser declines JP2 palettes and
channel definitions (OpenJPEG applies them), packed packet headers (PPM, PPT), progression order changes (POC),
tile-parts that are missing, out of order or running past the data, Part 2 and HTJ2K files, JP2 box layouts
OpenJPEG rejects or reads differently, tile-parts whose declared count (TNsot) OpenJPEG would act on, a colour
transform over components with different resolution counts, and coordinates of 2^30 or more. The GPU kernels set
error bits for the rest: a missing SOP or EPH marker, a segment past the end of the data, a PTERM check failure, a
zero-bit-plane count beyond the band's depth, an int32 overflow where OpenJPEG's builds differ (a 5/3 lifting sum,
or a 9/7 sample of exactly 2^31) and a few more; any of them declines the file. In a batch a file that sets an
error bit is decoded again on its own, so one bad file does not decline the others.

Size limits are checked from the headers before any large allocation: a file whose code-blocks, packets or
progression positions exceed what the GPU path supports is declined before its tables are built. The code-block
and packet counts are computed exactly from the header's numbers (each is a sum of products of an x part and a y
part, summed per tile column and per tile row), and the packet order of a position-driven progression (RPCL, PCRL,
CPRL), which is built in Python, is costed as positions on the precinct grid times components times resolutions
before it is walked; `docs/reference.md` lists the limits.

A file OpenJPEG rejects is rejected by both routes (`DecodeError`).

### 2.5 Batches, caches and memory

`decode(list)` and `decode_batch` prepare every file on the host, then decode them together: all code-blocks of
all files in one Tier-1 launch, all lines of a level in one wavelet launch. Files are grouped so that each group
fits within 80% of the free GPU memory. A file too large for the budget alone goes to OpenJPEG, and so does a
file whose decode meets a GPU error (out of memory, a CUDA error): the error is not the file's fault, and OpenJPEG
gives the same samples. In a batch, a group that meets one is decoded again file by file.

Two caches cut the fixed cost of a decode:

- **Layouts.** Files from one source often share their layout (size, tiling and coding parameters). The geometry
  and packet order of up to 64 layouts are kept, keyed by the image header and each tile's coding signature, within
  a size limit (`EJ2K_LAYOUT_CACHE_MB`).
- **Device tables.** The per-layout tables the kernels read (code-block positions, wavelet plans and so on) are
  uploaded once per layout and kept with it; they are dropped first when GPU memory runs short, and
  `clear_caches()` drops both caches.

### 2.6 Routes and self-configuration

`decode()` chooses a route for every call:

- **A file the GPU path declines goes to OpenJPEG**, with the reason in `img.reason`.
- **Otherwise the route predicted fastest for this image**: the GPU, OpenJPEG on all CPU threads, or OpenJPEG on
  one thread. No single size threshold predicts it. The GPU's time for one image has a latency floor set by its
  deepest code-blocks (each is decoded serially by one thread), so a 16-bit image with few samples can take longer
  on the GPU than a larger 8-bit one. OpenJPEG's time follows the compressed bytes and the samples, its thread
  scaling depends on the tiling, and for the smallest images one thread beats all of them. So each image is
  placed by four things its header gives, the compressed size, the decoded samples, the compressed size per
  code-block and the number of tiles, and the time ratios of the routes are taken from the three nearest measured
  examples in that (logarithmic) space, weighted by inverse distance, separately for 5/3 and 9/7 files. An image
  larger than every example gets at most the GPU/CPU ratio of the largest ones (the GPU's lead grows with size).
  The GPU is taken when it is predicted faster than the CPU. (An earlier version took it only when predicted at
  least 15% faster; outside the benchmark that sent more files to the slower route than it saved.)
- **The examples** are measured per machine (GPU, driver and CPU thread count) only when asked: by `configure()`,
  or once in the background on first use when `EJ2K_MEASURE=1` is set. Otherwise the examples measured on the
  development machine, shipped with the library, are used, and nothing is measured. The measurement: synthetic
  images (smooth and noisy RGB, smooth and noisy 16-bit gray, from 300 samples to 4 MP, some tiled, two with 4×4
  code-blocks; lossless, and lossy at two rates), encoded by Pillow's JPEG 2000 encoder and decoded on each route.
  It took a little over a minute on the development machine, and the result is kept in a settings file.
  `device_report()` says which examples are in use and whether a measurement is running. `cpu_below=<samples>` or
  `EJ2K_CPU_BELOW` replaces the prediction with a plain threshold; `cpu_below=0` always uses the GPU.
- **A list runs as one batch** on the GPU.

How well it predicts, on the benchmark files of Section 4 one at a time: `decode()` took
<!--claim:route-totals#1-->6654 ms in all, against <!--claim:route-totals#2-->6623 ms for always taking the fastest of
the three routes and <!--claim:route-totals#3-->6657 ms for always taking the GPU. On these files routing changes
little: file by file, `decode()` took on average <!--claim:route-per-file#1-->1.035 times the fastest route's time and
at worst <!--claim:route-per-file#2-->1.66 times; always taking the GPU, <!--claim:route-per-file#3-->1.051 and
<!--claim:route-per-file#4-->2.15. The gain is on small images, which are few here. The CPU route costs a little more
than OpenJPEG alone: reading the header for the prediction, and uploading the samples to the GPU, since `decode()`
returns CuPy arrays on every route (`to_host=True` skips the upload). The README's table of losses shows the cost
file by file.

The CPU route uses OpenJPEG with all threads, or one; OpenJPEG's samples do not depend on its thread count.

---

## 3. Evidence of exactness

### 3.1 The corpus

| set | files | what |
|---|---|---|
| conformance | 57 | OpenJPEG's test data, `input/conformance`: the ITU-T T.803 `p0_*` and `p1_*` codestreams and others |
| non-regression | 153 | OpenJPEG's test data, `input/nonregression`: many are crafted bad files |
| medical | 40 | DICOM WG04 test images (licence not stated): 20 lossless and 20 lossy (CT, MR, a 12-bit mammogram of 14 megapixels, radiography, ultrasound, colour visible light) |
| satellite | 5 | a Sentinel-2 L1C tile: bands at 60, 20 and 10 m (15-bit, 1024² tiles) and the true-colour image, up to 121 MP |
| generated | 893 | made by OpenJPEG's own encoder from imagecompression.info's 14 photos: 89 coding settings × 3 photos (each option of the encoder alone, lossless and lossy), tiny sizes, the 14 photos at full size (lossless RGB, lossless 16-bit gray, lossy RGB), a size ladder, 64 crops per size for the throughput tests, and a rate ladder |

### 3.2 The gate

`bench/gate.py` decodes every file on the GPU and compares a SHA-256 of the image box, each component's size,
offset, subsampling, precision and signedness, and every sample with the same hash of OpenJPEG's decode
(`bench/refhash.py`). A file counts as identical only after a real GPU decode with an equal hash. A file the GPU
path declines is recorded with its reason. A difference, a crash, or a file the GPU decodes but OpenJPEG rejects
fails the gate, and so does any file that was identical in the previous run and is not now. Each release runs every
mode over the whole corpus:

<!-- gates-table:start -->

Release `release20_20261201`, `gates_round.json`: every mode over the whole corpus. Different or failed: a sample, size or offset that differs, a crash, a file the GPU decodes but OpenJPEG rejects, or a file identical in the previous round and not now.

| mode | files | identical | declined | different or failed |
|---|---|---|---|---|
| Tier-2 on the native helper (the default) | 1,148 | 1,012 | 136 | 0 |
| the same, a second run | 1,148 | 1,012 | 136 | 0 |
| the native helper on one thread | 1,148 | 1,012 | 136 | 0 |
| Tier-2 on the GPU | 1,148 | 1,012 | 136 | 0 |
| batches of 16 | 1,148 | 1,012 | 136 | 0 |
| every file in one batch | 1,148 | 1,012 | 136 | 0 |
| batches, each result copied to the host as it is done | 1,148 | 1,012 | 136 | 0 |
| one at a time, copied to the host | 1,148 | 1,012 | 136 | 0 |
| Tier-1 forced: shared memory, compact passes | 1,148 | 1,012 | 136 | 0 |
| Tier-1 forced: shared memory, OpenJPEG's pass copies | 1,148 | 1,012 | 136 | 0 |
| Tier-1 forced: one code-block per warp, queued | 1,148 | 1,012 | 136 | 0 |
| Tier-1 forced: eight code-blocks per warp | 1,148 | 1,012 | 136 | 0 |
| Tier-1 forced: 32 code-blocks per warp | 1,148 | 1,012 | 136 | 0 |
| Tier-1: the largest code-blocks on a second kernel, every eligible lossy decode | 1,148 | 1,012 | 136 | 0 |
| wavelet columns: one thread per column | 1,148 | 1,012 | 136 | 0 |
| wavelet columns: copied back per level | 1,148 | 1,012 | 136 | 0 |
| planned as a 2 GB card | 1,148 | 1,007 | 141 | 0 |
| planned as a 2 GB card, batches | 1,148 | 1,007 | 141 | 0 |
| planned as a 2 GB card, batches copied to the host | 1,148 | 1,007 | 141 | 0 |

<!-- gates-table:end -->

Planned as a 2 GB card, five large files no longer fit the memory budget and go to OpenJPEG. Of the
<!--claim:gates#3-->136 files declined at full memory, OpenJPEG itself rejects
<!--claim:declined-opj-rejects-->83/136 (most are crafted bad files from its non-regression set); the others are
decoded by OpenJPEG on the CPU route. The most common reasons are JP2 channel definitions and palettes, malformed
headers, progression order changes, tile-part counts that differ from TNsot, and packed packet headers; every
file's status and reason is in the round's `gates_round*.json`.

### 3.3 Fuzzing

`bench/fuzz.py` mutates 84 small seed files (every coding setting, lossless and lossy) with bit flips, byte
overwrites, truncation, insertion, deletion, marker-aimed and packet-aimed changes and extreme 16-bit fields. Each
mutated file must decode to OpenJPEG's exact result (by the same hash) or be declined; a crash, a hang or a worker
that dies is a finding. Each release runs eight runs of 10,000 cases: Tier-2 on the CPU helper and on the GPU,
four Tier-1 kernels forced (the seeds are small, so they would otherwise all take a shared-memory one), batches
next to a known-good file whose result must not change, and the two-kernel Tier-1 head forced. This release:
<!--claim:fuzz#1-->80,000 cases, <!--claim:fuzz#2-->0 findings. The findings of the early rounds (a parser index error
on a truncated tile-part, tile components with no samples, malformed PLT segments, non-JPEG 2000 input) were fixed.

### 3.4 The first audit

Four reviewer agents (Claude, each run apart from the sessions that wrote the code; not people), each given the
code and the claim but not the author's conclusions, read one area each against
OpenJPEG 2.5.4's source: the parser, geometry and Tier-2; Tier-1, the wavelets and the 9/7; the API, routes,
batches and memory; and the evidence. They confirmed Tier-1, the 9/7, the colour transforms, the geometry, the
packet order and Tier-2 line by line, and found what follows, all fixed:

- **One case of different samples:** a tile split into tile-parts whose declared part count (TNsot) is set on a
  later part. OpenJPEG decodes the tile as soon as that count is reached and ignores later parts; the GPU path
  used them all. Such tiles are now declined.
- **Files OpenJPEG rejects that the GPU path accepted:** JP2 box layouts (the file-type box not second, a box
  before it), a 0xFF30 marker inside a tile-part header, an empty POC segment, coordinates near 2^31, a packet
  iterator over OpenJPEG's 32-bit limit. All now declined, with tests.
- **A 5/3 edge case where OpenJPEG's own builds differ:** at magnitudes near 2^30 its SIMD and plain C code use
  different formulas at the ends of a line. The GPU now declines any 5/3 lifting sum that leaves the int32 range.
- **Crashes on legal input:** the shared-memory Tier-1 kernel sized its memory from the widest and the tallest
  code-block (which can be different blocks) and could fail to launch; a file declaring 65,535 layers could make
  the Tier-2 tables reach hundreds of gigabytes; out-of-memory and CUDA errors reached the caller instead of
  falling back to OpenJPEG; with CuPy installed and no usable GPU, the CPU route failed on its upload.
- **State:** a damaged settings file broke every decode; a device table cached on one stream could be read from
  another before its copy finished; the self-check switched the GPU path off when memory was short.
- **Evidence:** the gate did not compare offsets or the image box; new declines did not fail it; the fuzzer never
  reached the global-memory Tier-1 kernel or batches; 9/7 had no file for most single coding options; the docs said
  OpenJPEG runs in non-strict mode (it runs in its default strict mode).

### 3.5 The second audit

A second audit by the same kind of agents, in three parts (the code; the documentation and its claims; the repository's hygiene and
licences), read the tree as it stood on 2026-11-30. What it found, all fixed in this release:

- **Decodes from several threads at once could give wrong samples.** The queue counter of the one-code-block-per-warp
  Tier-1 kernel was one variable shared by every launch, so two decodes running at the same time on different
  host threads could take each other's code-blocks. Each launch now has its own counter. The new concurrency gate
  (`bench/concurrency_gate.py`: four threads at once, through `decode()`, the GPU route, that kernel forced and
  `decode_batch`, every result compared with OpenJPEG's, with the routing measurement running alongside) found
  <!--claim:concurrency-old-code#2-->46 wrong results of <!--claim:concurrency-old-code#1-->1800 decodes on the code
  before the fix, and none since; it runs in every release.
- **Work nobody asked for.** The first decode in a process started a background measurement of the routing
  examples. It now runs only on `configure()` or with `EJ2K_MEASURE=1`.
- **Inputs read differently from OpenJPEG:** short boxes in the JP2 header, a second image header, a second colour
  box, a bits-per-component box of the wrong length, and a colour transform over components with different
  resolution counts are now handled, rejected or declined as OpenJPEG 2.5.4 does them; size limits are checked from
  the headers before large allocations; errors raised part-way through a GPU decode now wait for the GPU before
  memory is released.
- **Licences:** OpenJPEG's per-file notices are reproduced verbatim in `licenses/OpenJPEG-file-notices.txt`, the
  generated Tier-1 source carries those of the files it is made from, and every derived file points to them.
- **Claims:** the headline counts used the GPU route forced rather than `decode()`; nvJPEG2000 was called through
  one API only; this paper's performance section was from an older release; the reproduction script did not fetch
  the data; the fuzzing figure had no result file. All corrected here (Sections 3.3, 4 and 6).

### 3.6 The third audit

The same kind of agents read the tree again after the second audit's fixes (commit 14d9cd2 of the private development history, not in the public repository), in two parts (the code;
the documentation and its claims). What it found, all fixed in this release:

- **A table freed under a queued kernel.** When the memory budget released the cached GPU tables (from any thread),
  a Tier-1 kernel already queued on another CUDA stream could still be about to read them, and CuPy hands a freed
  block to the next allocation on the stream it came from. A decode now holds every cached table it reads until it
  returns. A test makes the race certain (the tables uploaded on one stream, the decode queued behind a busy kernel
  on another, the cache released and blocks of the same sizes overwritten by a kernel on the first): the code before
  the fix gave wrong samples in <!--claim:r1-old-new#1-->3 of <!--claim:r1-old-new#3-->3 runs, this code in
  <!--claim:r1-old-new#2-->0. The concurrency gate now also runs with one stream per thread while another thread keeps
  releasing the tables (<!--claim:concurrency-streams#3-->386,564 times in this release's run):
  <!--claim:concurrency-streams#2-->0 wrong of <!--claim:concurrency-streams#1-->1080. That gate alone gave no wrong
  result on the old code either: its threads seldom use one layout at the same moment, which the test forces.
- **A slow walk before any limit.** Files in a position-driven progression (RPCL, PCRL, CPRL) get their packet order
  from a walk over positions in Python, and a crafted header could make that walk take minutes. Its length is now
  computed from the header first, and a file over `EJ2K_POS_WALK_MAX` steps goes to OpenJPEG.
- **Smaller points:** colour boxes follow OpenJPEG's rules exactly; the layout cache is read safely while other
  threads add to it; a cached decline is raised as a new exception each time; every numeric setting goes through one
  parser that rejects infinities; the code-block and packet limits are computed exactly; `self_check()` follows the
  one-GPU rule.
- **Claims:** the charts showed nvJPEG2000's single call instead of its fastest path (they are now checked against
  the tables by `tools/doc_numbers.py`); `bench/reproduce.py` did not run every gate mode, the full fuzzing, the
  memory measurement or the cost of exactness, and now does, and `run.json` records a hash of the source; the
  product rows now use OpenJPEG's faster mode; the cost of exactness is measured on this release's source.

### 3.7 The self-check

Before the first GPU decode in a process, five built-in codestreams (lossless and lossy, gray and RGB, 8, 12 and 16
bits, tiles, precincts, odd offsets, all code-block modes, SOP/EPH) are decoded through each of the five Tier-1
kernels and as one batch, with the Tier-2 route in use, and compared with stored hashes of OpenJPEG 2.5.4's
samples. If any differs the GPU path is switched off with a warning and `decode()` returns OpenJPEG's samples.

---

## 4. Performance

All times: one GTX 1070 (8 GB, PCIe 3.0 ×8) and an i7-6700 (4 cores, 8 threads), Windows 10; from the file's bytes
in host memory to the samples in GPU memory (GPU decoders) or host memory (OpenJPEG). Each decoder decodes the file
once to warm up (so the layout cache is warm), then seven timed decodes, of which the median is kept (a CPU decode
over 2 s is timed once). Before each GPU decoder runs, CuPy's cached memory is released, the GPU runs a warm-up
kernel so that its clock is up, and nvJPEG2000 gets a fresh handle; both GPU decoders read the compressed bytes from
the caller's buffer. The results are in `bench/results/release20_20261201`, written by `bench/reproduce.py`
(Section 6); every table below is generated from them by `tools/readme_tables.py` and checked by
`tools/doc_numbers.py`.

**How nvJPEG2000 was called.** Through its single call `nvjpeg2kDecode` with a default handle for every file; on
the multi-tile satellite files also through `nvjpeg2kDecodeImage` with decode parameters, and tile by tile through
`nvjpeg2kDecodeTile` on 1 to 32 host threads, each with its own decode state and CUDA stream
(`bench/nvj_paths.py`). On those files the tile-by-tile path was its fastest, and that is the time shown. Every
handle came from `nvjpeg2kCreateSimple` (default allocators and backend); other allocators, backends and memory
padding settings were not tried. On
single-tile photos the paths were within <!--claim:nvj-paths-single-tile-->0.6% of `nvjpeg2kDecode`
(`nvj_paths_photos.json`). Its samples were the same on every path.

### 4.1 One image at a time

<!-- single-table:start -->

Release `release20_20261201`; ms per image. decode(): "(CPU)" marks a file it sent to OpenJPEG on all CPU threads, "(CPU, 1 thread)" on one. Fastest in bold; the forced GPU route is shown for reference and not ranked.

| image | decode() | GPU route forced | nvJPEG2000 | OpenJPEG, 8 threads | OpenJPEG, 1 thread |
|---|---|---|---|---|---|
| photo, 39 MP, RGB 8-bit, lossless | **210** | 211 | 676 | 2,412 | 9,219 |
| photo, 39 MP, RGB 8-bit, lossy | **106** | 106 | 128 | 1,147 | 2,325 |
| photo, 39 MP, 16-bit gray, lossless | **220** | 220 | 659 | 1,782 | 8,506 |
| Sentinel-2 band B02, 121 MP, 15-bit, lossless, 121 tiles | **210** | 210 | 2,558 † | 1,968 | 7,776 |
| Sentinel-2 true colour, 121 MP, RGB 8-bit, lossless, 1,849 tiles | **516** | 515 | 2,345 † | 8,828 | 13,037 |
| Sentinel-2 band B01, 3.4 MP, 15-bit, lossless, 100 tiles, 4×4 code-blocks | **34.1** | 34.0 | 49.5 † | 889 | 333 |
| photo crop, 16 MP, RGB 8-bit, lossless | **131** | 131 | 302 | 999 | 4,061 |
| photo crop, 4 MP, RGB 8-bit, lossless | **62.7** | 62.5 | 87.8 | 249 | 1,075 |
| photo crop, 1 MP, RGB 8-bit, lossless | **27.2** | 26.9 | 29.5 | 60.3 | 264 |
| photo crop, 0.25 MP, RGB 8-bit, lossless | **16.3** | 16.3 | 16.7 | 19.5 | 63.7 |
| photo crop, 16 MP, RGB 8-bit, lossy | **60.0** | 60.0 | 61.6 | 426 | 940 |
| photo crop, 4 MP, RGB 8-bit, lossy | **20.4** | 20.3 | 22.4 | 114 | 214 |
| photo crop, 1 MP, RGB 8-bit, lossy | **10.9** | 10.9 | 12.6 | 29.6 | 49.6 |
| photo crop, 0.25 MP, RGB 8-bit, lossy | **6.69** | 6.59 | 8.93 | 10.8 | 11.1 |
| photo crop, 0.06 MP, RGB 8-bit, lossy | 3.92 (CPU) | 5.09 | 6.58 | 4.15 | **2.37** |

† nvJPEG2000's fastest path measured on this file (bench/nvj_paths.py: nvjpeg2kDecode, nvjpeg2kDecodeImage, or nvjpeg2kDecodeTile on 1 to 16 threads), lower than its single nvjpeg2kDecode call.

<!-- single-table:end -->

End to end, with the result in host memory: `decode(to_host=True)`, whose output is the narrowest type that holds
the samples and whose CPU route skips the upload; nvJPEG2000's output (8 or 16 bits) copied to the host with the
same page-locked pool; OpenJPEG as above:

<!-- host-table:start -->

Release `release20_20261201`; ms per image, the samples in host memory; nvJPEG2000 through its single nvjpeg2kDecode call, then the copy. Fastest in bold.

| image | decode(to_host=True) | nvJPEG2000 + copy to host | OpenJPEG, 8 threads | OpenJPEG, 1 thread | output type |
|---|---|---|---|---|---|
| photo, 39 MP, RGB 8-bit, lossless | **229** | 696 | 2,412 | 9,219 | uint8 |
| photo, 39 MP, RGB 8-bit, lossy | **125** | 146 | 1,147 | 2,325 | uint8 |
| photo, 39 MP, 16-bit gray, lossless | **233** | 672 | 1,782 | 8,506 | uint16 |
| Sentinel-2 band B02, 121 MP, 15-bit, lossless, 121 tiles | **249** | 4,244 | 1,968 | 7,776 | uint16 |
| Sentinel-2 true colour, 121 MP, RGB 8-bit, lossless, 1,849 tiles | **599** | 3,313 | 8,828 | 13,037 | uint8 |
| Sentinel-2 band B01, 3.4 MP, 15-bit, lossless, 100 tiles, 4×4 code-blocks | **35.9** | 81.5 | 889 | 333 | uint16 |
| photo crop, 16 MP, RGB 8-bit, lossless | **139** | 310 | 999 | 4,061 | uint8 |
| photo crop, 4 MP, RGB 8-bit, lossless | **64.8** | 90.1 | 249 | 1,075 | uint8 |
| photo crop, 1 MP, RGB 8-bit, lossless | **27.8** | 30.2 | 60.3 | 264 | uint8 |
| photo crop, 0.25 MP, RGB 8-bit, lossless | **16.7** | 17.0 | 19.5 | 63.7 | uint8 |
| photo crop, 16 MP, RGB 8-bit, lossy | **67.5** | 69.3 | 426 | 940 | uint8 |
| photo crop, 4 MP, RGB 8-bit, lossy | **22.9** | 24.9 | 114 | 214 | uint8 |
| photo crop, 1 MP, RGB 8-bit, lossy | **12.1** | 13.4 | 29.6 | 49.6 | uint8 |
| photo crop, 0.25 MP, RGB 8-bit, lossy | **6.98** | 9.41 | 10.8 | 11.1 | uint8 |
| photo crop, 0.06 MP, RGB 8-bit, lossy | 2.80 (CPU) | 6.93 | 4.15 | **2.37** | uint8 |

<!-- host-table:end -->

![Lossless decode time, one image at a time, for this library through decode(), nvJPEG2000 and OpenJPEG on 8 threads, on photos and Sentinel-2 files; the values are in the table above.](images/decode-time.png)

![Lossy decode time, one image at a time, for the same decoders on lossy photos; the values are in the table above.](images/decode-time-lossy.png)

By size, on crops of one photo, and by compressed size, one 4 MP crop at eleven lossy rates (every decoder slows
as the bits per pixel grow: there is more for Tier-1 to decode):

![Lossless decode speed by image size, in megapixels per second, for this library through decode(), nvJPEG2000 and OpenJPEG on 8 threads.](images/decode-speed-by-size.png)

![Lossy decode speed by image size, in megapixels per second, for the same decoders.](images/decode-speed-by-size-lossy.png)

![Lossy decode speed by bits per pixel on one 4 MP crop, for the same decoders.](images/decode-speed-by-bpp.png)

### 4.2 Small images

![Small images one at a time: the GPU route, OpenJPEG on all threads and on one thread, and nvJPEG2000; decode() takes the CPU route where OpenJPEG is faster.](images/small-images.png)

Below about a quarter of a megapixel the GPU's fixed costs (a launch per stage, at least one code-block's serial decode) take longer
than OpenJPEG on the CPU needs for the whole image, so `decode()` sends those images to OpenJPEG; the README's
table of losses lists every benchmark file on which another decoder is faster than `decode()`. Times this small
vary between runs for every decoder.

### 4.3 Many images

Images per second, 64 different crops of the 14 photos per size, one call to `decode_batch`. nvJPEG2000 ran in its
own process, so that GPU memory either decoder keeps between calls cannot push the other into Windows' paging of GPU
memory. Its 0.12.0 header (`nvjpeg2k.h`) declares no call that decodes more than one image, so it ran several
decoders on parallel streams, as NVIDIA's samples do for many images.

<!-- batch-table:start -->

Release `release20_20261201`; images per second, 64 different crops per size in one call; best in bold. nvJPEG2000 0.12.0's header (nvjpeg2k.h) declares no call that decodes more than one image, so it ran 2, 4, 8 and 16 decoders on parallel CUDA streams (the fastest shown) and, separately, one call per image.

| images | decode_batch | one decode() per image | nvJPEG2000, decoders on parallel streams | nvJPEG2000, one call per image | OpenJPEG, 8 images at once on 8 threads | nvJPEG2000 identical |
|---|---|---|---|---|---|---|
| 0.06 MP lossless | **832** | 119 | 153 | 92 | 368 | 64/64 |
| 0.25 MP lossless | **433** | 69 | 123 | 72 | 96 | 64/64 |
| 1 MP lossless | **166** | 44 | 51 | 42 | 24 | 64/64 |
| 4 MP lossless | **44** | 18 | 14 | 13 | 5.6 | 64/64 |
| 0.06 MP lossy | **1,326** | 228 | 209 | 179 | 1,110 | 5/64 |
| 0.25 MP lossy | **845** | 149 | 130 | 109 | 269 | 2/64 |
| 1 MP lossy | **346** | 84 | 90 | 73 | 62 | 0/64 |
| 4 MP lossy | **94** | 43 | 41 | 38 | 13 | 0/64 |

<!-- batch-table:end -->

![Many lossless images: images per second for decode_batch, nvJPEG2000 and OpenJPEG; the values are in the table above.](images/batch-lossless.png)

![Many lossy images: images per second for the same decoders; the values are in the table above.](images/batch-lossy.png)

### 4.4 Cold starts

The tables are for a warm layout (the same file decoded before). In a fresh process the import of CuPy and the
library, the loading of the kernels from the library's own cache (`kernels/` in the settings folder), the arithmetic
check (cached once per toolchain), the self-check and the first decode of each new layout add to the first call; `bench/first_call.py` measures them. Compiling the kernels the first time on a machine was not
timed.

### 4.5 Where the time goes

Per stage on the GPU route (`bench/stage_profile.py`):

<!-- stages-table:start -->

Release `release20_20261201`; ms, median of the profiled decodes. Each stage is timed with CUDA events and a synchronisation, so the stages add up to more than the plain decode in the last column.

| image | host | Tier-2 | gather | Tier-1 | wavelet | colour and output | sum | plain decode |
|---|---|---|---|---|---|---|---|---|
| photo, 39 MP, RGB 8-bit, lossy | 2.09 | 6.10 | 1.88 | 74.0 | 19.5 | 7.45 | 111 | 108 |
| photo crop, 4 MP, RGB 8-bit, lossy | 0.29 | 0.72 | 0.65 | 25.7 | 3.05 | 1.19 | 31.6 | 20.4 |
| photo crop, 1 MP, RGB 8-bit, lossless | 0.32 | 0.66 | 0.82 | 24.6 | 1.92 | 0.62 | 28.9 | 27.3 |
| photo crop, 0.25 MP, RGB 8-bit, lossless | 0.22 | 0.27 | 0.56 | 14.5 | 1.43 | 0.47 | 17.4 | 16.8 |
| photo crop, 1 MP, RGB 8-bit, lossy | 0.26 | 0.25 | 0.60 | 14.5 | 1.70 | 0.64 | 18.0 | 11.0 |
| photo, 39 MP, RGB 8-bit, lossless | 1.75 | 21.7 | 9.35 | 163 | 17.4 | 7.26 | 220 | 214 |

<!-- stages-table:end -->

Tier-1 dominates. Each code-block is decoded by one GPU thread, serially, bit decision after bit decision. A 1 MP
RGB image has about 900 code-blocks, far fewer than the GPU can run at once, so the time is that of the slowest
block, and each of its steps waits on memory. In large images the GPU is full and throughput takes over.

What was tried against that latency, before the kernels of Section 2.1 settled:

<!--historical:step 4-->

| Tier-1 kernel, 1 MP RGB lossless (894 code-blocks) | Tier-1 ms |
|---|---|
| 32 code-blocks per warp, interleaved in global memory | 89.7 |
| shared memory, one thread per code-block (about seven per multiprocessor) | 92.0 |
| one code-block per warp, global memory | 61.4 |
| one code-block per warp, arrays in local memory (cached in L1) | 66.0 |
| one code-block per warp, global loads cached in L1 | 69.9 |

<!--/historical-->

Taking the lanes of a warp off each other's branches helped; caching did not, because one code-block's decode is a
long chain of dependent memory accesses and its arrays (about 28 KB) do not stay in a 48 KB L1.

nvJPEG2000 is closed source, and only its overall decode times were used here. A faster Tier-1 for one image at a
time would need a different design, one that decodes one code-block with several threads, for example context
formation in parallel and the MQ decoder on one lane.

---

## 5. Limitations

- **One machine.** Every number is from one GTX 1070 on Windows 10. Linux, newer GPUs and other drivers were not
  run.
- **One GPU per process.** A process uses the GPU that was current at its first GPU decode; a call made while
  another device is current goes to OpenJPEG.
- **One reference build.** The samples are OpenJPEG 2.5.4's built without floating-point contraction; the reference
  is the MSVC build for x86-64, whose disassembly holds no fused multiply-add instruction. A build that contracts
  gives other lossy (9/7) samples; lossless files are unaffected. That is the default of GCC and Clang where the CPU
  has FMA, as on ARM (Apple, Graviton, Jetson, Grace): on an Apple M4, clang's default Release build of OpenJPEG
  2.5.4 differed from the reference on 474 of the 1,148 gate files, all lossy, while a build with `-ffp-contract=off`
  matched on all 1,148 (an observation of the Mac port, whose results file is not yet published; `docs/CLAIMS.md`).
  GCC builds and Clang on x86-64 were not compared. MuPDF's ARM copy of OpenJPEG has NEON 9/7 code that a compiler
  may fuse.
- **Precision above 16 bits** is allowed by the parser but no file in the corpus has it.
- **Not supported on the GPU** (declined to OpenJPEG): HTJ2K, Part 2, POC, PPM/PPT, JP2 palettes and channel
  definitions, reduced resolutions, layer limits and area decodes (there is no API for them).
- **Small images:** OpenJPEG on the CPU is as fast or faster under about a quarter of a megapixel, and `decode()`
  routes those there (Section 4.2).
- **GPU memory.** The GPU path needs much more GPU memory than nvJPEG2000 (the table below; nvJPEG2000 decoded the
  121 MP band with under 1 GB in use), and an image too large for the budget (80% of the free memory) is
  decoded by OpenJPEG on the CPU, exactly but at CPU speed. On a smaller card a whole product takes longer: the
  Sentinel-2 L1C product, planned as a 2 GB card, took <!--claim:s2-cards-t31tcj#1-->26.41 s (as a 4 GB card
  <!--claim:s2-cards-t31tcj#2-->12.12 s), against <!--claim:s2-product-t31tcj#2-->19.27 s for nvJPEG2000 on this 8 GB
  card. The largest map timed in the heritage set took <!--claim:heritage-map-largest#1-->9.42 s through `decode()`
  against <!--claim:heritage-map-largest#2-->7.72 s for OpenJPEG called directly; the difference is `decode()`'s
  own work around OpenJPEG (the size check, narrowing the samples, returning them in GPU memory), not broken down
  further.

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
- **GPU memory pressure on Windows:** when other code holds much of the GPU's memory, the driver may page it and a
  large decode slows down sharply.

---

## 6. Reproducing the results

- `python bench/reproduce.py --lib <libopenjp2 2.5.4> --fuzz-cases 10000`: the whole chain in one command. It
  fetches the data from the original sources (`bench/fetch_datasets.py`), checks every file's SHA-256 against
  `bench/datasets.json`, and makes the derived files with OpenJPEG's encoder. Then it runs the identity gate in all
  19 modes, the fuzzing, the concurrency gate, every benchmark, the smaller-card runs, the memory measurement, the
  stage profile and the cost of exactness; records the machine, driver, commit and a source id (a hash of the
  files under `src/` and `native/`, which survives a rewritten history) in `run.json`; draws the charts; and prints
  each claim of `docs/CLAIMS.md` computed from the run beside the published value. `docs/DATASETS.md` describes
  each step. A release's results folder is this command's output; its download step has also been run from the
  network, into empty folders, with every file equal to its listed hash afterwards.
- `python bench/quick_check.py`: synthetic images made with Pillow, needing no data. It decodes them on the GPU
  route and with OpenJPEG, checks every sample, times both, checks a batch, and prints the machine and
  `device_report()`.
- `python bench/fuzz.py --seeds <dir> --cases N --seed S --out <json>`: the fuzzing each release runs, 8 runs of
  10,000 cases.

---
## 7. Prior work and credit

- **OpenJPEG** (Université catholique de Louvain and contributors, BSD-2): the reference. Tier-1, Tier-2, the
  wavelets and the colour transforms here are ported from its 2.5.4 source; its licence and per-file notices are in
  `licenses/`.
- **NVIDIA nvJPEG2000** (version 0.12.0, the version measured): NVIDIA's closed-source GPU JPEG 2000 codec. It was
  measured here (Sections 1 and 4): identical to OpenJPEG on lossless files, not on lossy ones.
- **CUJ2K** (an open-source JPEG 2000 encoder for CUDA GPUs, SourceForge): an early GPU JPEG 2000 codec, for
  encoding.
- **j2k and j2k-cuda** (Rust crates): a JPEG 2000 / HTJ2K codec with CUDA paths.
- **GPU-oriented redesigns of the coder** (for example the bitplane coder of Aulí-Llinàs and colleagues at the
  Universitat Autònoma de Barcelona) change the coding itself to suit the GPU, so their files are not JPEG 2000
  Part 1 codestreams.

This library decodes classic (Part 1) JPEG 2000 on the GPU with every sample equal to OpenJPEG's, lossless and
lossy, declines to OpenJPEG every case it does not reproduce, and ships the evidence for it (corpus gates, fuzzing,
a concurrency gate, a self-check on each GPU).

## 8. How it was built

Luke Riley built exact-gpu-jpeg2000 with Claude Code, Anthropic's coding agent. It follows exact-gpu-jpeg, the same
author's JPEG library, in method: port the reference's arithmetic, decline what is not reproduced, and gate every
change on byte identity against the reference and on fuzzing.

---

## Appendix: test configuration

Windows 10 (64-bit); an NVIDIA GTX 1070 (8 GB, compute capability 6.1) on a PCIe 3.0 ×8 link; an Intel i7-6700 (4
cores, 8 threads); Python 3.12, CuPy 14.2.0 with the CUDA 12 runtime packages from pip; OpenJPEG 2.5.4 built with
MSVC (default build, no fused multiply-add instructions); Pillow with OpenJPEG 2.5.4 inside; nvJPEG2000 0.12.0. The gates, the fuzzing, the
performance figures and the cost of exactness: release 20 (`bench/results/release20_20261201`, whose `run.json`
records the commit, a hash of the source, the driver, the operating system and the GPU). Version 0.1.0 changes one
source file of release 20's, outside the decode code (the version string, `device_report()` and `self_check()`);
release 21 (`bench/results/release21_20261202`) re-ran the data check, the gates in every mode, the fuzzing and the
concurrency gates on 0.1.0's source with the same results (`docs/CLAIMS.md`). The development
history and the earlier measurements are in [`bench/results/HISTORY.md`](../bench/results/HISTORY.md).
