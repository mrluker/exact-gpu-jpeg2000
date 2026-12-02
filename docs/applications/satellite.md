# Satellite and Earth observation

## Who uses JPEG 2000 here, and why

The European Space Agency distributes every Sentinel-2 image as JPEG 2000: each of the 13 spectral bands of a
110 km square tile is one `.jp2` file, plus a true-colour image (TCI). Level-1C products hold top-of-atmosphere
reflectance, Level-2A products surface reflectance with scene classification and atmospheric layers at 10, 20 and
60 m. The format was chosen for its lossless compression of 15-bit data, its tiling, and the ability to read a
region or a lower resolution without decoding the whole file. Other missions and archives deliver JPEG 2000 too
(Pléiades and SPOT 6/7 among them).

A band of 10980 × 10980 samples is 120 million values; a whole Level-1C product is several hundred megabytes of
compressed data. Pipelines that build mosaics, compute indices or train models over many tiles spend a large part of
their time just decoding.

## What exact output means here

A remote-sensing pipeline is usually validated once, end to end, against a reference: indices, classifications,
change maps. Decoding with this library gives the same samples as OpenJPEG 2.5.4 (the decoder behind GDAL's
JP2OpenJPEG driver and many other tools), bit for bit, on every band we tested. Moving decoding to the GPU therefore
changes no downstream number: the validation still holds, and results stay reproducible between a CPU and a GPU
machine. Sentinel-2 bands are lossless, so there is no "close enough": a decoder that differs in one sample differs
from the data ESA published.

## Benchmark data

Three products from Google Cloud's public copy of the Copernicus Sentinel-2 archive, fetched without an account and
checked against the archive's MD5 per file (`docs/DATASETS.md`):

| product | files | what is in it |
|---|---|---|
| L1C T33UWP, 2023-07-11 | 14 | 13 bands and TCI; 10 m bands 10980 × 10980 in 121 tiles (TCI: 1,849), 60 m bands 1830 × 1830 in 100 tiles of 4 × 4 code-blocks |
| L1C T31TCJ, 2024-07-13 | 14 | the same, a later processing baseline |
| L2A T33UWP, 2023-07-11 | 36 | every band at 10, 20 and 60 m, with AOT, WVP, SCL and TCI |

Licence: Copernicus Sentinel data are free and open. "Contains modified Copernicus Sentinel data 2023, 2024."

## Results

Every one of the Sentinel-2 files decodes to exactly OpenJPEG's samples (<!--claim:s2-identical#1-->64/64, every file
of the five product batches below, all on the GPU: <!--claim:s2-identical#2-->64/64). Times are from the file's bytes in
host memory to the samples in GPU memory, on a GTX 1070 (`docs/CLAIMS.md` gives the machine).

**How nvJPEG2000 was called.** On these multi-tile bands its single call `nvjpeg2kDecode` is not its fastest way:
decoding the tiles itself with `nvjpeg2kDecodeTile` on several host threads (the fastest of the counts measured,
`docs/CLAIMS.md`), each with its own decode state and CUDA stream, was <!--claim:s2-nvj-tile-gain#1-->1.2 to <!--claim:s2-nvj-tile-gain#2-->1.7 times faster
(`bench/nvj_paths.py`; `nvjpeg2kDecodeImage` was about as fast as `nvjpeg2kDecode`). Both are shown; its samples were
the same on every path.

**One band at a time** (ms, median of 5):

| image | this library | nvJPEG2000, fastest path | nvJPEG2000, `nvjpeg2kDecode` |
|---|---|---|---|
| 10 m band B02, 10980 × 10980, 121 tiles | <!--claim:s2-b02-checked#1-->213.4 | <!--claim:s2-b02-checked#2-->2558.1 | <!--claim:s2-b02-checked#3-->4209 |
| 10 m band B08 | <!--claim:s2-b08-checked#1-->232.5 | <!--claim:s2-b08-checked#2-->2677.5 | <!--claim:s2-b08-checked#3-->4329 |
| B02 of another tile and year (T31TCJ, 2024) | <!--claim:s2-t31tcj-b02-checked#1-->346.9 | <!--claim:s2-t31tcj-b02-checked#2-->3601.1 | <!--claim:s2-t31tcj-b02-checked#3-->4459.2 |
| B02 of the L2A product (surface reflectance) | <!--claim:s2-l2a-b02-checked#1-->231.7 | <!--claim:s2-l2a-b02-checked#2-->2652.9 | <!--claim:s2-l2a-b02-checked#3-->4261.9 |
| true-colour image, 10980 × 10980 RGB | <!--claim:s2-tci-checked#1-->515.7 | <!--claim:s2-tci-checked#2-->2344.8 | <!--claim:s2-tci-checked#3-->3246.4 |
| 20 m band B05, 5490 × 5490, 473,344 code-blocks | <!--claim:s2-b05-gpu#1-->104.9 | <!--claim:s2-b05-gpu#2-->201.3 | <!--claim:s2-b05-gpu#3-->285.3 |
| 60 m band B01, 1830 × 1830, 210,454 code-blocks | <!--claim:s2-b01-gpu#1-->39.5 | <!--claim:s2-b01-gpu#2-->49.5 | <!--claim:s2-b01-gpu#3-->82.9 |

**A whole product at once** (seconds for every file of the product; this library: one `decode_batch` call;
nvJPEG2000: the fastest of its ways measured, the bands spread over 1, 2 or 4 worker threads, each with its own
decoder and stream, or each band in turn decoded tile by tile on 16, 24 or 32 threads; OpenJPEG: all 8 CPU threads,
in the faster of its two modes, one band per thread or all threads on each band in turn):

| product | this library | nvJPEG2000 | OpenJPEG |
|---|---|---|---|
| L1C T31TCJ, 13 bands and TCI | <!--claim:s2-product-t31tcj#1-->3.25 | <!--claim:s2-product-t31tcj#2-->19.27 | <!--claim:s2-product-t31tcj#3-->34.45 |
| L1C T33UWP, 13 bands and TCI | <!--claim:s2-product-t33uwp-l1c#1-->2.18 | <!--claim:s2-product-t33uwp-l1c#2-->14.42 | <!--claim:s2-product-t33uwp-l1c#3-->19.72 |
| L2A T33UWP, the 7 files at 10 m | <!--claim:s2-product-l2a-10m#1-->1.67 | <!--claim:s2-product-l2a-10m#2-->19.58 | <!--claim:s2-product-l2a-10m#3-->17 |
| L2A T33UWP, the 14 files at 20 m | <!--claim:s2-product-l2a-20m#1-->1.46 | <!--claim:s2-product-l2a-20m#2-->2.83 | <!--claim:s2-product-l2a-20m#3-->9.44 |
| L2A T33UWP, the 15 files at 60 m | <!--claim:s2-product-l2a-60m#1-->0.54 | <!--claim:s2-product-l2a-60m#2-->0.83 | <!--claim:s2-product-l2a-60m#3-->1.36 |

On the L2A 10 m folder OpenJPEG on all CPU threads (<!--claim:s2-product-l2a-10m#3-->17 s) was faster than
nvJPEG2000's fastest measured way (<!--claim:s2-product-l2a-10m#2-->19.58 s).

A batch takes about the time of decoding the bands one by one with this library: a band of hundreds of thousands
of code-blocks already fills the GPU, so `decode_batch` decodes such files on their own and merges only small ones.

## Where we lose

On this hardware, with an 8 GB card, neither nvJPEG2000 nor OpenJPEG was faster on any of the seven bands timed
one at a time or on any of the five products as a whole. Things to know:

- **Memory.** This library needs much more GPU memory than nvJPEG2000: a 10 m band needs well over 1 GB to decode
  and the true-colour image several GB (the memory table in the README), where nvJPEG2000 decodes a 10 m band in under 1 GB. On a
  smaller card the large bands go to OpenJPEG, exactly but at CPU speed. Planned as a 2 GB card
  (`EJ2K_GPU_MEMORY_MB=2048`), the L1C T31TCJ product took <!--claim:s2-cards-t31tcj#1-->26.41 s, slower than
  nvJPEG2000's <!--claim:s2-product-t31tcj#2-->19.27 s on the full card; as a 4 GB card <!--claim:s2-cards-t31tcj#2-->12.12 s.
- **Whole folders on small cards.** By default `decode_batch` returns every result in GPU memory, so the results it
  already holds count against the room for the next file. The L2A 20 m folder took
  <!--claim:s2-cards-l2a-20m#1-->6.8 s in one call planned as a 2 GB card (<!--claim:s2-cards-l2a-20m#2-->1.46 s as a
  4 GB card); with `decode_batch(..., to_host=True)`, which copies each band to host memory as soon as it is decoded
  and frees its GPU memory, <!--claim:s2-cards-l2a-20m-tohost#1-->1.6 s (<!--claim:s2-cards-l2a-20m-tohost#2-->1.6 s).
  Every band is identical either way.
- On the 60 m bands most of the time is host work (reading the packet headers of 210,000 tiny code-blocks), done on
  all CPU threads; a slower or busier CPU gives a slower decode.
- Reduced-resolution decoding (reading 1/2 or 1/4 of the resolution, as viewers do) is not supported yet.

## How to use it

```python
import glob
import exact_gpu_jpeg2000 as ej2k

img = ej2k.decode("T33UWP_20230711T094549_B02.jp2")      # CuPy array on the GPU, OpenJPEG's exact samples
band = img.components[0]                                    # (10980, 10980) uint16

product = sorted(glob.glob("IMG_DATA/*.jp2"))
bands = ej2k.decode_batch(product)                          # one Image per file, in order
host = ej2k.decode(product[0], to_host=True)                # NumPy, copied through page-locked memory
```

`decode` picks the GPU or OpenJPEG on the CPU for each image from measured examples (`ej2k.configure()` measures
them on your machine); a file the GPU path does not reproduce exactly goes to OpenJPEG. `ej2k.device_report()`
shows the choices.

## What has been tested

One GPU, a GTX 1070 (Pascal, 8 GB), on Windows 10 with an 8-thread CPU. Linux and newer GPUs have not been run yet.
Every measurement on this page comes from one run of `bench/reproduce.py` (see `docs/DATASETS.md`), which fetches the
products, checks every file's hash and runs the measurements. Its download step has also been run from the
network, with every file of every data set equal to its listed hash afterwards (`docs/DATASETS.md`).
