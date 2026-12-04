# Every name, option and variable

## Functions

| name | what it does |
|---|---|
| `decode(src, *, gpu=True, cpu_below=None, dtype="narrow", to_host=False)` | Decode one file (a path or bytes) and return an `Image`; given a list or tuple, decode them together and return a list (`decode_batch`). A file the GPU path does not reproduce exactly goes to OpenJPEG. Otherwise, with `cpu_below=None`, the route predicted fastest for this image: the GPU, OpenJPEG on all CPU threads, or OpenJPEG on one thread, predicted from examples measured on this machine (or, until `configure()` is run, on the development machine). `cpu_below=<samples>` pins a plain threshold instead: fewer decoded samples (pixels × components) go to OpenJPEG on all CPU threads; `0` always uses the GPU. `gpu=False` always uses OpenJPEG. `img.reason` says which route ran and why. `dtype` and `to_host`: see [Output types](#output-types). |
| `decode_batch(srcs, *, gpu=True, dtype="narrow", to_host=False)` | Decode several files in one GPU pass: their code-blocks share the Tier-1 launch and their lines the wavelet launches. Files are grouped to fit the memory budget. A file the GPU path declines is decoded by OpenJPEG; a file OpenJPEG rejects raises `DecodeError` naming its position in the list. Batches always use the GPU route (no `cpu_below`). |
| `decode_cpu(src, threads=1, dtype="narrow")` | OpenJPEG's own decode, the reference: an `Image` with NumPy components (the same types as `decode`; `dtype="int32"` for OpenJPEG's own int32) and `path="cpu"`. |
| `self_check()` | Decode the built-in codestreams (lossless and lossy) on the GPU, through each of the five Tier-1 kernel builds (shared memory in the compact and in OpenJPEG's own form, one, eight and 32 code-blocks per warp) and as a batch, and compare every sample with OpenJPEG 2.5.4's stored hashes. Returns a report; it also runs once per process before the first GPU decode. It follows the one-GPU rule: when another device is current than the one the process decodes on, it does not run and says so. |
| `device_report()` | What the library found and chose: its version, the OpenJPEG version and path (and whether it is 2.5.4), whether the GPU path is on and why not, the self-check result, the arithmetic check's result (`arithmetic_check`), the Tier-2 route and why, the memory budget, the routing thresholds and their source, and the GPU. |
| `configure(save=True)` | Measure the routing examples now (about a minute; needs Pillow): synthetic images, lossless and lossy, timed on the GPU route and on OpenJPEG with all threads and with one; kept in the settings file for this machine. Nothing is measured unless you call it (or set `EJ2K_MEASURE=1`); until then the examples measured on the development machine are used. |
| `clear_caches()` | Release what the library keeps between calls: the cached layouts (their host tables and the GPU tables kept with them), this thread's page-locked gather buffer, the pooled page-locked host blocks no array holds, and CuPy's cached blocks. |

## `Image`

| field | |
|---|---|
| `components` | one array per component, (height, width), of its [output type](#output-types): CuPy on both routes (the CPU route uploads), NumPy with `to_host=True` and from `decode_cpu` |
| `info` | per component: `dx`, `dy` (subsampling), `x0`, `y0`, `w`, `h`, `prec`, `sgnd` |
| `path` | `"gpu"` or `"cpu"` |
| `reason` | why the CPU route was taken (`None` on the GPU route) |
| `warnings` | OpenJPEG's warnings, on the CPU route |
| `on_gpu` | `True` when the components are CuPy arrays; `False` when they are NumPy (`to_host=True`, or the CPU route's upload was not possible: `reason` says why) |
| `to_array()` | the components stacked as (H, W, C), when they all have the same size |

## Output types

Every sample is OpenJPEG's value. Only the array type differs:

| `dtype` | component precision | type |
|---|---|---|
| `"narrow"` (default) | 1 to 8 bits | `uint8`, or `int8` when signed |
| `"narrow"` | 9 to 16 bits | `uint16`, or `int16` when signed |
| `"narrow"` | 17 bits and more | `int32` |
| `"int32"` | any | `int32`, OpenJPEG's own type |

OpenJPEG clamps every sample to its component's precision, so the narrow types hold every value it can return.
`to_host=True` copies the result to host memory (NumPy) before returning; the CPU route then skips its upload. A
narrow type is a quarter (8-bit) or half (16-bit) of int32's size, in GPU memory and in the copy to the host.
The GPU route copies into page-locked (pinned) NumPy arrays lent from a pool: the copy runs at the link's rate
instead of faulting in fresh pageable memory page by page (6.0 against 2.4 GB/s on a GTX 1070 over PCIe x8). The
arrays are ordinary, writable NumPy arrays; each returns its block to the pool when it is freed, and blocks of
similar size (four sizes per octave) are reused. The pool lends at most `EJ2K_PINNED_MAX_MB` to arrays still held
and keeps at most `EJ2K_PINNED_CACHE_MB` of released blocks; above those, or when page-locked memory runs out, the
copy is a plain `.get()`. `device_report()["host_copies"]` shows the limits, what is in use and how often the
plain copy was taken.

## Threads, GPUs and memory kept

- Decodes may overlap: several threads may call `decode`, `decode_batch` and `decode_cpu` at once, each on the
  default stream or on its own CuPy stream. Each GPU decode has its own work queues and buffers; the cached layouts
  and the page-locked pools are shared under locks, and a decode keeps the cached GPU tables it reads until it
  returns, even if another thread's memory budget releases them meanwhile. A gate (`bench/concurrency_gate.py`, run
  at every release) decodes with four threads at once, on the default stream and on one stream per thread while
  another thread keeps releasing the cached tables, and checks every result.
- One process uses one GPU: the first one it decodes on (CuPy's current device then). A decode while another
  device is current goes to OpenJPEG, and `reason` says so. Use one process per GPU.
- Kept between calls: up to 64 layouts (`EJ2K_LAYOUT_CACHE_MB` in all, host and GPU tables together; the GPU tables
  are dropped first when a decode would otherwise not fit), one page-locked gather buffer per thread (up to
  `EJ2K_GATHER_KEEP_MB`), and the pooled host blocks above. `clear_caches()` releases them.
- Size limits are checked from the header before any table is built (the code-block and packet counts are exact,
  computed from the header's numbers): more than 2^31 samples, more than 8,388,608 code-blocks
  (`EJ2K_CODEBLOCKS_MAX`), more than 4,194,304 packets (`EJ2K_PACKETS_MAX`), segment tables beyond 2^31 entries, or
  a position-driven progression (RPCL, PCRL, CPRL) with more than 2,097,152 packets (`EJ2K_POS_PACKETS_MAX`) or
  whose packet order takes more than 4,194,304 steps to build (`EJ2K_POS_WALK_MAX`: positions on the precinct grid
  times components times resolutions; that order is built in Python, about 2 microseconds a step on the development
  machine) go to OpenJPEG. The largest benchmark file has 1.42 million code-blocks; the largest walk in the test
  corpus is 50,784 steps.

## Exceptions

| name | when |
|---|---|
| `DecodeError` | OpenJPEG, the reference, rejects the file; so does this library, on both routes. Also raised, before OpenJPEG or the GPU runs, for a file on which OpenJPEG 2.5.4 would write past the end of a heap buffer (a TLM marker listing fewer tile-parts for a tile than the tile has; the message begins "refused:") |

## Environment variables

| variable | default | effect |
|---|---|---|
| `EJ2K_OPENJPEG` | (search) | path to libopenjp2; otherwise a copy next to the package, then the system's search path |
| `EJ2K_TIER2` | `auto` | `auto` or `cpu`: Tier-2 in the native helper when it loads, else on the GPU; `gpu`: always the GPU kernel |
| `EJ2K_T2` | (next to the package) | path to the native helper; `off` disables it |
| `EJ2K_T2_THREADS` | the CPU's thread count | the native helper decodes the tiles of a multi-tile image on up to this many threads; `1`: one tile after another (single-tile images always are) |
| `EJ2K_CPU_BELOW` | unset | replaces the predicted routing with one threshold in decoded samples for both paths (below it: OpenJPEG on all CPU threads); `0` always uses the GPU for one image |
| `EJ2K_SETTINGS_DIR` | `%LOCALAPPDATA%\exact_gpu_jpeg2000` or `~/.cache/exact_gpu_jpeg2000` | where the measured routing examples are kept (`settings.json`, one entry per GPU, driver and CPU thread count), the arithmetic check's verdict (`arithmetic_check.json`; a failed verdict stays until the toolchain's key changes or the file is deleted) and the compiled kernels (`kernels/`) |
| `EJ2K_MEASURE` | unset | `1`: measure the routing examples once in the background on the first routed decode, when this machine has none (as `configure()` does in the foreground; its timings overlap your decodes). Otherwise nothing is measured unless `configure()` is called |
| `EJ2K_NO_MEASURE` | unset | set: never measure, even with `EJ2K_MEASURE=1`; the stored examples, or the development machine's, are used |
| `EJ2K_PINNED` | `auto` | `off`: `to_host=True` copies with plain `.get()` into pageable memory |
| `EJ2K_PINNED_MAX_MB` | a quarter of the RAM (at least 256) | page-locked memory the pool lends to host arrays still held; above it, plain `.get()` |
| `EJ2K_PINNED_CACHE_MB` | a sixteenth of the RAM, 128 to 2,048 | released page-locked blocks kept for reuse; beyond it they are freed |
| `EJ2K_GPU_BUDGET` | `0.8` | the share of the free GPU memory (free device memory plus CuPy's cached blocks) one decode, or one group of a batch, may plan for; a file that needs more is decoded by OpenJPEG on the CPU. The estimate is conservative: on a GTX 1070 the measured peak was at most 99% of it per file (a 10980 x 10980 RGB band) and 56-80% per batch call (`bench/mem_peak.py`, `bench/results/release20_20261201/memory.json`; for decodes of a few MB the reading is a lower bound, as the pool can serve them from partly used blocks) |
| `EJ2K_GPU_MEMORY_MB` | unset | plan as if the card had this much memory (what CuPy already holds in use counts against it): to run as a smaller card would, or to leave memory to other work. The results a `decode_batch` call already holds in GPU memory count too, so on a small card a whole product in one call can send its last files to OpenJPEG; with `to_host=True` each result is copied out as it is done and no longer counts (`docs/applications/satellite.md`) |
| `EJ2K_DEBUG_BATCH` | unset | print each batch group's size, memory estimate and budget (to stdout; for tuning) |
| `EJ2K_BATCH_ALONE_CB` | `16000` | `decode_batch` decodes a file of at least this many code-blocks on its own (it fills the GPU alone; merging it costs host work and memory) and merges the smaller ones; `0`: every file merged. Tuned on a GTX 1070 (15 SMs): files of 4,000 to 16,000 blocks never gained from merging there, 29,671 and more always lost; a rule tied to the card's size waits for measurements on other GPUs |
| `EJ2K_SELFCHECK` | `1` | `0`: skip the self-check and the arithmetic check before the first GPU decode, so 9/7 files stay on the GPU whatever the toolchain (not recommended on a new GPU) |
| `EJ2K_T1_SMEM_PASSES` | `3000` | decodes with at most this many coding passes in total may use the shared-memory Tier-1 kernel (lossless always, lossy up to `EJ2K_T1_SMEM_LOSSY_MAX_CB` code-blocks); `0` never |
| `EJ2K_T1_SMEM_OPJ_MAX_CB` | `72` | lossless decodes on the shared-memory kernel with at most this many code-blocks use its build from OpenJPEG's own copies of the passes (faster when few blocks run at once); `0` never |
| `EJ2K_T1_SMEM_LOSSY_MAX_CB` | `600` | lossy decodes within `EJ2K_T1_SMEM_PASSES` with at most this many code-blocks use the shared-memory kernel built from OpenJPEG's own copies; `0` never |
| `EJ2K_T1_WPB_MAX_CB` | `16000` | other lossy decodes with at most this many code-blocks use the one-code-block-per-warp Tier-1 kernel, larger ones the 8-per-warp kernel; `0` never the one-per-warp kernel for lossy decodes |
| `EJ2K_T1_WPB_MAX_PASSES` | `40000` | lossless decodes above `EJ2K_T1_SMEM_PASSES` with at most this many coding passes in all and at most `EJ2K_T1_WPB_LOSSLESS_MAX_CB` code-blocks use the one-code-block-per-warp kernel; `0` never |
| `EJ2K_T1_WPB_LOSSLESS_MAX_CB` | `2400` | the code-block limit of the one-code-block-per-warp kernel for lossless decodes (above it the 8-per-warp kernel is faster even with few passes per block); `0` never |
| `EJ2K_T1_SPLIT_TAIL` | `3.0` | lossy decodes on the one-code-block-per-warp kernel (Tier-2 on the CPU) whose largest code-block holds at least this many times the compressed bytes per warp slot (all bytes / 960) decode their largest code-blocks on the shared-memory kernel on a second stream, at the same time as the others; `0` always (when the route allows it) |
| `EJ2K_T1_SPLIT_HEAD` | (8 up to 2,000 code-blocks, else 4) | how many code-blocks those decodes send to the shared-memory kernel; `0` never |
| `EJ2K_T1_WPB_SPARSE_MAX_PASSES` | `60000` | lossless decodes above the one-per-warp limits still use that kernel when they have at most this many coding passes and at most `EJ2K_T1_WPB_SPARSE_MAX_CB` code-blocks with any pass (blocks without passes cost the kernel nothing); `0` never |
| `EJ2K_T1_WPB_SPARSE_MAX_CB` | `1300` | that limit on non-empty code-blocks |
| `EJ2K_T1_WPB8_LOSSLESS_MAX_CB` | `3200` | lossless decodes with at most this many code-blocks use the 8-per-warp kernel whatever their passes (above `EJ2K_T1_WPB8_MAX_PASSES` the 32-per-warp kernel wins only with many blocks); `0` never |
| `EJ2K_T1_WPB8_MAX_PASSES` | `100000` | other lossless decodes with at most this many coding passes in all use the 8-per-warp Tier-1 kernel, larger ones the 32-per-warp kernel; `0` never the 8-per-warp kernel for lossless decodes |
| `EJ2K_DWT97_COLS` | `tiled` | the 9/7 column pass: `tiled` (32 × 64 tiles lifted in shared memory; with the 5/3 columns in one pass per column, each level's result stays in the second buffer when every tile component allows it), `copy` (results copied back after every level, the earlier 5/3 column kernel) or `lines` (one thread per column, the earlier kernel); the same samples every way |
| `EJ2K_NVRTC_OPTS` | empty | extra NVRTC options for the kernels, for tuning; options that change float arithmetic (`--fmad`, `--use_fast_math`, `--ftz`, `--prec-div`, `--prec-sqrt`) are dropped, and the kernels are always compiled with `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true` (since 0.1.4; earlier versions compiled through CuPy's RawModule, which adds `-ftz=true`) |
| `CUDA_VISIBLE_DEVICES` | (CUDA's) | when it hides every GPU (empty, or a first entry such as `-1`), every decode takes the CPU route without starting CUDA at all: with NVIDIA's Windows driver 560.94, a CUDA start that failed for want of a visible device crashed the process a moment later whenever another process held most of the GPU's memory |
| `EJ2K_DEBUG_T1` | unset | print the number of code-blocks and coding passes of each Tier-1 launch (to stdout; for tuning) |
| `EJ2K_LAYOUT_CACHE_MB` | `512` | the host and GPU tables the layout cache may keep in all; least recently used layouts go first |
| `EJ2K_GATHER_KEEP_MB` | `256` | a thread keeps its page-locked buffer for the compressed data between decodes only up to this size |
| `EJ2K_POS_PACKETS_MAX` | `2097152` | a file whose position-driven progression (RPCL, PCRL, CPRL) has more packets goes to OpenJPEG |
| `EJ2K_POS_WALK_MAX` | `4194304` | a file whose position-driven packet order takes more steps to build goes to OpenJPEG |
| `EJ2K_CODEBLOCKS_MAX` | `8388608` | a file with more code-blocks goes to OpenJPEG (at most 33,554,432) |
| `EJ2K_PACKETS_MAX` | `4194304` | a file with more packets goes to OpenJPEG (at most 16,777,216) |

A variable whose value does not parse, or is out of range, is ignored with one warning (the default is used).
