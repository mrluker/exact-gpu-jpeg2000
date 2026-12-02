# Digital libraries and archives

## Who uses JPEG 2000 here, and why

Libraries, archives and museums keep their digitised collections as JPEG 2000. The Library of Congress serves its
maps, photographs and prints as JP2 files; the Internet Archive stores the page images of millions of scanned books
as JP2; many national libraries use it as their preservation or access format, and IIIF image servers deliver
regions and zoom levels of such files to viewers. The format suits them because one file holds a very large image,
lossless or visually lossless, and can be read in tiles or at a lower resolution.

The work is of two kinds: very large single images (a city map can be hundreds of megapixels) and long runs of
pages (a book is hundreds of page images, a newspaper run millions). Both are decoded far more often than they are
written: every view, every derivative, every OCR or analysis pass.

## What exact output means here

An archive's master file is the record; derivatives (access copies, thumbnails, text recognition, measurements)
are meant to be reproducible from it. Decoding with this library gives OpenJPEG 2.5.4's samples bit for bit, so a
derivative made on a GPU equals the one made on a CPU pipeline built on OpenJPEG, and a checksum of decoded pixels
can be compared across systems. These test files were made by other encoders than OpenJPEG (their comment markers
name LuraWave and Kakadu), so this is also a test of exactness on files from the wider ecosystem.

## Benchmark data

Two public sets (`docs/DATASETS.md`):

| set | files | what is in it | rights |
|---|---|---|---|
| Library of Congress, "Maps of Cities" (Free to Use) | 48 | bird's-eye views and city maps, 4 to 750 megapixels, RGB | free to use and reuse; no item has a rights advisory |
| Internet Archive, "Specimens of borders and ornaments..." (about 1903) | 356 | page images scanned at 400 ppi, about six megapixels RGB each | not in copyright in the US |

Credit: Library of Congress, Geography and Map Division; Internet Archive.

## Results

Machine and methods in `docs/CLAIMS.md`. Times from the file's bytes in host memory to the samples in GPU memory.

**Exactness.** Every map decoded on the GPU equals OpenJPEG's samples (<!--claim:heritage-maps-identical-->46/46),
and so does every page of the book (<!--claim:heritage-book-identical-->356/356).

**Large maps, one at a time.** `decode()` takes the GPU route for <!--claim:heritage-maps-gpu-->46/48 maps. A 39 MP
map takes <!--claim:heritage-map-39mp#1-->95.8 ms, against <!--claim:heritage-map-39mp#2-->1027.6 ms for OpenJPEG on all
8 CPU threads; across the maps on the GPU route, OpenJPEG on all threads took <!--claim:heritage-maps-vs-opj#1-->5.9
to <!--claim:heritage-maps-vs-opj#3-->14.3 times as long (a median <!--claim:heritage-maps-vs-opj#2-->11.1).

nvJPEG2000 0.12.0 decoded <!--claim:heritage-maps-nvj-->4/48 of the maps. On the others its decode call returned
status 3 (NVJPEG2K_STATUS_BAD_JPEG). Those maps, and only those, use SOP and EPH markers (optional markers that
delimit packets). The same happens with files we encoded ourselves from open photographs: nvJPEG2000 returned status
3 for <!--claim:nvj-sop-eph-open#1-->6/6 files with SOP and EPH markers and decoded
<!--claim:nvj-sop-eph-open#2-->12/12 files without them (`bench/nvj_markers.py`). Its documentation states no such
limit; we report what we observed on that version and did not investigate further. On the maps it does decode it
took <!--claim:heritage-maps-nvj-range#1-->4.3 to <!--claim:heritage-maps-nvj-range#2-->7.9 times as long as this
library; on a 100 MP map, <!--claim:heritage-map-nvj-100mp#2-->1696.3 ms against <!--claim:heritage-map-nvj-100mp#1-->214.4.

**A book of pages** (pages per second; this library: `decode_batch` on 16 pages at a time; nvJPEG2000: its fastest
of 1, 2 and 4 worker threads; OpenJPEG: all 8 CPU threads, one page each):

| | this library | nvJPEG2000 | OpenJPEG |
|---|---|---|---|
| 356 page images | <!--claim:heritage-book#1-->73.7 | <!--claim:heritage-book#2-->25.9 | <!--claim:heritage-book#3-->8.8 |

## Where we lose

- **Images larger than the GPU.** Two maps are decoded by OpenJPEG on the CPU, exactly but slowly: a 279 MP map
  needs more GPU memory than this 8 GB card allows a decode, and a 750 MP map has more than 2^31 samples, which the
  GPU path does not handle (OpenJPEG took about three minutes). Through `decode()` the 279 MP map took
  <!--claim:heritage-map-largest#1-->9.42 s against <!--claim:heritage-map-largest#2-->7.72 s for OpenJPEG called
  directly. Decoding such images on the GPU a group of tiles at a time is a candidate for a later release.
- **Smaller cards.** A whole book does not fit in GPU memory at once; decode it in chunks (16 pages per call here).
  With `EJ2K_GPU_MEMORY_MB=2048` (planning as a 2 GB card would) the book still decoded on the GPU, in smaller
  groups: <!--claim:heritage-book-2gb#2-->356 pages on the GPU, <!--claim:heritage-book-2gb#1-->356 identical,
  <!--claim:heritage-book-2gb#3-->48.4 pages per second against <!--claim:heritage-book#1-->73.7 on the full card
  (`bench/results/release20_20261201/cards/cap2048_book.json`).
- Reduced-resolution and region decoding (what IIIF viewers ask for) are not supported yet: a decode always
  produces the full image.

## How to use it

```python
import glob
import exact_gpu_jpeg2000 as ej2k

img = ej2k.decode("pm001066.jp2")                       # one large master; GPU or OpenJPEG, whichever is faster here
rgb = img.to_array()                                    # (H, W, 3) when every component has the same size

pages = sorted(glob.glob("book_jp2/*.jp2"))
for i in range(0, len(pages), 16):                      # 16 pages per call keeps GPU memory bounded
    for page in ej2k.decode_batch(pages[i:i + 16], to_host=True):
        ...                                             # NumPy arrays, OpenJPEG's exact samples
```

## What has been tested

One GPU, a GTX 1070 (Pascal, 8 GB), on Windows 10 with an 8-thread CPU; the 48 maps and the 356-page book above.
Not tested yet: Linux, newer GPUs, IIIF-style region requests.
Every measurement on this page comes from one run of `bench/reproduce.py` (see `docs/DATASETS.md`), which fetches the
maps and the book, checks every file's hash and runs the measurements. Its download step has also been run from the
network, with every file of every data set equal to its listed hash afterwards (`docs/DATASETS.md`).
