# Medical imaging

## Who uses JPEG 2000 here, and why

DICOM, the standard for medical images, has carried JPEG 2000 since 2002: a CT, MR or X-ray image is stored as a
JPEG 2000 codestream inside the DICOM file, either lossless (transfer syntax 1.2.840.10008.1.2.4.90) or lossy
(1.2.840.10008.1.2.4.91). Archives (PACS) and viewers use it to keep large studies small without losing anything,
and the format handles the 12- and 16-bit, signed and unsigned samples medical images need.

The real workload is a series: a CT study is hundreds of slices of 512 × 512, an MR perfusion study can be
thousands of small slices. A viewer opening a study, or a model reading a cohort, decodes them all.

## What exact output means here

For a lossless image the decoded samples *are* the diagnostic data: a decoder that differs in one value has not
reproduced the image. For lossy images there is no single right answer in the standard, so the reference matters:
OpenJPEG is the JPEG 2000 decoder behind several open-source DICOM toolkits (GDCM, pydicom's OpenJPEG plugin), and a measurement made on a CPU pipeline (a volume, a density,
a model's input) should come out the same when the decoding moves to a GPU. This library returns OpenJPEG 2.5.4's
samples bit for bit, lossless and lossy, on every slice we tested, so validating the faster path against the
existing one is a comparison of identical arrays.

## Benchmark data

Three series from The Cancer Imaging Archive, public and de-identified, without a data use agreement, encoded here
with OpenJPEG 2.5.4's own encoder, once lossless and once lossy (rate 10), at each series' bit depth
(`bench/make_medical.py`, `docs/DATASETS.md`):

| series | slices | samples | collection, licence |
|---|---|---|---|
| CT, chest (LIDC-IDRI-0001) | 133 | 512 × 512, signed 16-bit | LIDC-IDRI, CC BY 3.0 |
| MR T2 (UPENN-GBM-00001) | 192 | 320 × 256, unsigned 16-bit | UPENN-GBM, CC BY 4.0 |
| MR perfusion (UPENN-GBM-00001) | 900 | 128 × 128, unsigned 12-bit | UPENN-GBM, CC BY 4.0 |

Also tested, in their own table below: the DICOM WG04 compression samples (40 files), which are public but whose
licence is not stated.

## Results

Every slice of every series, lossless and lossy, decodes to exactly OpenJPEG's samples (2,450 files, checked file
by file in the release's `series_ours.json`). Machine and methods in `docs/CLAIMS.md`.

**A whole series** (slices per second; this library: the whole series in one `decode_batch` call; nvJPEG2000: the
best of 1, 2, 4, 8 and 16 worker threads, each with its own decoder and stream; OpenJPEG: all 8 CPU threads, one
slice each):

| series | this library | nvJPEG2000 | OpenJPEG |
|---|---|---|---|
| CT, lossless | <!--claim:series-ct-lossless#1-->758 | <!--claim:series-ct-lossless#2-->49 | <!--claim:series-ct-lossless-opj-->171 |
| MR T2, lossless | <!--claim:series-mr-t2-lossless#1-->1576 | <!--claim:series-mr-t2-lossless#2-->78.1 | <!--claim:series-mr-t2-lossless-opj-->874 |
| MR perfusion, lossless | <!--claim:series-mr-perf-lossless#1-->3568 | <!--claim:series-mr-perf-lossless#2-->57.3 | <!--claim:series-mr-perf-lossless-opj-->1653 |
| CT, lossy | <!--claim:series-ct-lossy#1-->727 | <!--claim:series-ct-lossy#2-->67.5 | <!--claim:series-ct-lossy-opj-->411 |
| MR T2, lossy | <!--claim:series-mr-t2-lossy#1-->1765 | <!--claim:series-mr-t2-lossy#2-->114.2 | <!--claim:series-mr-t2-lossy-opj-->1259 |
| MR perfusion, lossy | <!--claim:series-mr-perf-lossy#1-->4532 | <!--claim:series-mr-perf-lossy#2-->227.2 | <!--claim:series-mr-perf-lossy-opj-->2817 |

Why the gap: `decode_batch` puts the code-blocks of every slice of the series into one Tier-1 launch, so the GPU is
full although one slice would occupy a sliver of it. nvJPEG2000 decodes one image at a time, and its time per
slice is almost all waiting for the GPU; running it on more threads, each with its own decoder and stream, gained
little. Its GPU clock and memory use are recorded with each run (`nvj_series.json`): neither a slow clock nor paging
explains the difference.

**One slice on its own** is a different story. On the GPU route a lossless CT slice takes
<!--claim:slice-ct-lossless#1-->14 ms (nvJPEG2000: <!--claim:slice-ct-lossless#2-->22.5) and a 128 × 128
perfusion slice <!--claim:slice-mr-perf-lossless#1-->10.9 ms (nvJPEG2000: <!--claim:slice-mr-perf-lossless#2-->17.9), but
OpenJPEG on the CPU is as fast or faster for one small image. `decode()` predicts this from measured examples (the
ones shipped with the library, or your machine's after `ej2k.configure()`) and sends single small slices to
OpenJPEG, still exact. Decode series with `decode_batch`.

## Where we lose

- **Single small slices**: OpenJPEG on the CPU, as above; `decode()` routes them there.
- **WG04 samples** (public samples, licence not stated): `decode()` is faster than nvJPEG2000 on
  <!--claim:won-wg04-->30/40. nvJPEG2000 is faster on the rest, mostly lossless images by a few percent, and on one tiny
  image whose decode is all fixed overhead (which `decode()` sends to OpenJPEG). Several are within a few percent
  either way and change sides from one release run to the next. The full table:

<!-- wg04-table:start -->

DICOM WG04 compression samples: public samples, licence not stated (`docs/DATASETS.md`). Release `release20_20261201`: 40 of 40 identical to OpenJPEG; this library, as `decode()` is called, faster than nvJPEG2000 on 30 of 40. Times in ms, one image at a time; the route `decode()` took, and the GPU route forced for reference.

| file | coding | MP | decode() | route | GPU route | nvJPEG2000 | faster |
|---|---|---|---|---|---|---|---|
| CT1_J2KR | lossless | 0.26 | 11.2 | CPU | 14.8 | 22.6 | this library |
| CT1_J2KI | lossy | 0.26 | 4.6 | CPU | 5.1 | 6.8 | this library |
| CT2_J2KR | lossless | 0.26 | 10.9 | CPU | 12.6 | 19.9 | this library |
| CT2_J2KI | lossy | 0.26 | 3.7 | CPU | 3.7 | 4.6 | this library |
| MG1_J2KR | lossless | 14.29 | 102.3 | GPU | 101.9 | 145.9 | this library |
| MG1_J2KI | lossy | 14.29 | 44.5 | GPU | 44.1 | 43.5 | nvJPEG2000 |
| MR1_J2KR | lossless | 0.26 | 13.4 | CPU | 16.0 | 24.2 | this library |
| MR1_J2KI | lossy | 0.26 | 4.1 | CPU | 4.6 | 6.1 | this library |
| MR2_J2KR | lossless | 1.05 | 21.1 | GPU | 21.1 | 21.1 | nvJPEG2000 |
| MR2_J2KI | lossy | 1.05 | 9.6 | GPU | 9.2 | 11.9 | this library |
| MR3_J2KR | lossless | 0.26 | 10.3 | CPU | 12.9 | 20.2 | this library |
| MR3_J2KI | lossy | 0.26 | 3.3 | CPU | 4.0 | 5.2 | this library |
| MR4_J2KR | lossless | 0.26 | 9.2 | CPU | 10.5 | 16.7 | this library |
| MR4_J2KI | lossy | 0.26 | 5.0 | CPU | 6.9 | 10.7 | this library |
| NM1_J2KR | lossless | 0.26 | 8.8 | CPU | 10.3 | 13.2 | this library |
| NM1_J2KI | lossy | 0.26 | 2.8 | CPU | 1.9 | 0.8 | nvJPEG2000 |
| RG1_J2KR | lossless | 3.60 | 62.5 | GPU | 62.5 | 67.1 | this library |
| RG1_J2KI | lossy | 3.60 | 23.3 | GPU | 23.2 | 28.7 | this library |
| RG2_J2KR | lossless | 3.77 | 32.2 | GPU | 32.5 | 33.2 | this library |
| RG2_J2KI | lossy | 3.77 | 21.9 | GPU | 21.8 | 29.2 | this library |
| RG3_J2KR | lossless | 3.10 | 23.3 | GPU | 23.0 | 22.2 | nvJPEG2000 |
| RG3_J2KI | lossy | 3.10 | 17.6 | GPU | 17.3 | 25.4 | this library |
| SC1_J2KR | lossless | 5.09 | 54.6 | GPU | 54.4 | 50.1 | nvJPEG2000 |
| SC1_J2KI | lossy | 5.09 | 31.9 | GPU | 31.8 | 38.3 | this library |
| US1_J2KR | lossless | 0.31 | 16.6 | GPU | 16.6 | 16.3 | nvJPEG2000 |
| US1_J2KI | lossy | 0.31 | 11.1 | GPU | 10.5 | 14.8 | this library |
| VL1_J2KR | lossless | 0.37 | 14.7 | GPU | 14.0 | 13.9 | nvJPEG2000 |
| VL1_J2KI | lossy | 0.37 | 10.0 | GPU | 9.7 | 13.5 | this library |
| VL2_J2KR | lossless | 0.37 | 17.3 | GPU | 17.0 | 16.9 | nvJPEG2000 |
| VL2_J2KI | lossy | 0.37 | 10.4 | GPU | 10.4 | 14.3 | this library |
| VL3_J2KR | lossless | 0.37 | 15.9 | GPU | 15.9 | 15.1 | nvJPEG2000 |
| VL3_J2KI | lossy | 0.37 | 10.3 | GPU | 9.7 | 13.8 | this library |
| VL4_J2KR | lossless | 4.16 | 57.0 | GPU | 57.2 | 83.1 | this library |
| VL4_J2KI | lossy | 4.16 | 27.8 | GPU | 27.5 | 33.7 | this library |
| VL5_J2KR | lossless | 8.92 | 123.1 | GPU | 123.1 | 210.4 | this library |
| VL5_J2KI | lossy | 8.92 | 40.2 | GPU | 40.2 | 46.9 | this library |
| VL6_J2KR | lossless | 0.37 | 19.8 | GPU | 19.6 | 20.0 | this library |
| VL6_J2KI | lossy | 0.37 | 11.7 | GPU | 11.9 | 16.6 | this library |
| XA1_J2KR | lossless | 1.05 | 17.5 | GPU | 17.4 | 17.1 | nvJPEG2000 |
| XA1_J2KI | lossy | 1.05 | 11.1 | GPU | 11.0 | 16.0 | this library |

<!-- wg04-table:end -->

## How to use it

DICOM files wrap the JPEG 2000 codestream in encapsulated pixel data; take the codestream out with your DICOM
toolkit (for pydicom, the bytes of each frame of `ds.PixelData`; `tools/dicom_j2k.py` shows the layout), then:

```python
import cupy as cp
import exact_gpu_jpeg2000 as ej2k

# frame_bytes: your code, returning the JPEG 2000 codestream of a DICOM file's frame
slices = [frame_bytes(f) for f in series_files]          # one JPEG 2000 codestream per slice
images = ej2k.decode_batch(slices)                       # one GPU pass for the series
volume = cp.stack([im.components[0] for im in images])   # CuPy, OpenJPEG's exact samples (int16 / uint16)

one = ej2k.decode(slices[0])                             # a single slice: routed to the faster of GPU and CPU
host = ej2k.decode_batch(slices, to_host=True)           # NumPy instead of CuPy
```

Output types are the narrowest that hold the samples (uint16 / int16 for 12- and 16-bit data); `dtype="int32"`
gives OpenJPEG's own int32.

## What has been tested

One GPU, a GTX 1070 (Pascal, 8 GB), on Windows 10 with an 8-thread CPU; three TCIA series and the WG04 samples.
Not tested yet: Linux, newer GPUs. Not done on the GPU: HTJ2K (High-Throughput JPEG 2000, DICOM's newer transfer
syntaxes); `decode()` hands such files to OpenJPEG, so they decode, on the CPU. The library reads JPEG 2000
codestreams, not DICOM files: taking the codestream out of the DICOM file is left to your toolkit.
Every measurement on this page comes from one run of `bench/reproduce.py` (see `docs/DATASETS.md`), which fetches the
series from TCIA (and encodes them), checks every file's hash and runs the measurements. Its download step has also
been run from the network, with every file of every data set equal to its listed hash afterwards (`docs/DATASETS.md`).
