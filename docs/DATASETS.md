# Datasets

Every image the tests and benchmarks read, where it comes from, its licence, and how to get exactly the same bytes.
No image is stored in this repository. Files are fetched from their original sources, or made by this repository's
scripts from fetched inputs with a pinned encoder; `bench/datasets.json` lists every file with its size, SHA-256,
source and licence, and `bench/sources.json` every archive they come from, so a copy can be checked byte for byte.
One command fetches, checks and makes everything, and another runs every published measurement again: see
[Getting the data and reproducing the results](#getting-the-data-and-reproducing-the-results).

Headline claims (README, `docs/CLAIMS.md`, the application write-ups) use only public sets whose stated terms allow
use and redistribution: open licences (Copernicus, CC BY, the Library of Congress's Free to Use, public domain) and,
for the photographs, imagecompression.info's terms, which allow free redistribution but not sale (below). In this
repository "public data" and the claim names ending in `-open` mean these sets. Sets whose licence is not stated are
still tested and reported, in tables of their own, and never counted in a headline number.

## Summary

| set | files | bytes | licence | in headline claims |
|---|---|---|---|---|
| Photo sets made from the imagecompression.info photos (`generated/`) | 893 | 1,502,986,894 | imagecompression.info terms (below) | yes |
| Sentinel-2 L1C and L2A bands | 64 | 1,687,506,600 | Copernicus Sentinel data, free and open | yes |
| CT and MR series from TCIA, encoded here (`medical-series/`) | 2,450 | 52,726,955 | CC BY 3.0 (CT), CC BY 4.0 (MR) | yes |
| Library of Congress "Maps of Cities" JP2 masters | 48 | 736,676,768 | Library of Congress Free to Use (no rights advisory on any item) | yes |
| Internet Archive book, 356 page images (`heritage/`) | 356 | 141,075,877 | not in copyright in the US (published about 1903) | yes |
| DICOM WG04 compression samples (`nema-j2k/`) | 40 | 53,990,443 | not stated | no: own table |
| ITU-T T.803 conformance codestreams, via openjpeg-data | 57 | 28,661,234 | ITU site terms: non-commercial use, no redistribution | no: gates only |
| OpenJPEG non-regression files (openjpeg-data) | 153 | 47,727,155 | not stated | no: gates only |

Counts and sizes are those of `bench/datasets.json` (2026-11-30).

**The general benchmark** (`bench/bench.py`, one image at a time; the headline counts of the README) is 77 files
from public sets plus the 40 WG04 samples, reported apart. The 77 are less varied than the number suggests:

| part | files | what |
|---|---|---|
| `ladder/` | 42 | the 14 photographs at full size (3.4 to 39 MP) in three codings: 8-bit RGB lossless, 8-bit RGB lossy, 16-bit gray lossless |
| `sizes/` | 18 | centre crops of one photograph (big_building) at nine sizes from 0.06 to 16 MP, lossless and lossy |
| `bpp/` | 12 | one 4 MP crop of the same photograph at 11 lossy rates and lossless |
| Sentinel-2 | 5 | four bands and the true-colour image of one L1C tile (T33UWP), made by ESA's encoder |

The 72 photo files are OpenJPEG's own encodes with its default settings apart from the rate: they test sizes,
depths and rates, not other encoders or coding options (the gate corpus and the field sets do that).

## Photo sets (`generated/`)

**Source.** The 8-bit RGB and 16-bit gray test photographs of imagecompression.info:
`https://imagecompression.info/test_images/rgb8bit.zip` and `.../gray16bit.zip`: fourteen images of 3.4 to 39 MP,
each in both sets.

**Terms (not an open licence: free redistribution, no sale).** The page grants "full redistribution and publication rights" on four conditions: the origin of the
pictures must not be misrepresented; altered versions must be plainly marked as such; the material must not be sold;
the notice must be kept with any distribution. Every file in `generated/` is an altered version (a crop and a JPEG 2000
encode) and is marked as such here. This repository does not redistribute them; the make script builds them from the
original archives.

**Attribution.** Test images from imagecompression.info (Rawzor); photographs by Pete Fraser, Tony Story, Wayne J.
Cosshall, David Coffin, Bruce Lindbloom, rawsamples.ch and raw.fotosite.pl. Crops and JPEG 2000 encodes made by
exact-gpu-jpeg2000 (altered versions).

**Groups.**

| group | files | made by | what |
|---|---|---|---|
| `sizes/` | 18 | `bench/make_sizes.py` | centre crops of big_building at 0.06 to 16 MP, lossless and lossy (rate 20) |
| `bpp/` | 12 | `bench/make_bpp.py` | one 4 MP crop at 11 lossy rates and lossless |
| `ladder/` | 42 | `bench/make_generated.py` | every photo at full size: 8-bit RGB lossless and lossy, 16-bit gray lossless |
| `matrix/` | 267 | `bench/make_generated.py` | one coding feature per setting (tiles, precincts, progressions, layers, code-block styles, ROI, bit depths, subsampling...), on crops of three photos |
| `tiny/` | 42 | `bench/make_generated.py` | 1x1 to 257x255 images in six settings |
| `batchset/` | 512 | `bench/make_batchset.py` | 64 different crops of the photos at each of 0.06, 0.25, 1 and 4 MP, lossless and lossy |

All are encoded by OpenJPEG 2.5.4's `opj_compress` (built from the release source, `bench/sources.json`
`openjpeg-2.5.4`) with the arguments each script records; crops are at fixed positions (no randomness). `generated/manifest.json` records the
source photo, crop and encoder arguments of every matrix, tiny and ladder file.

## Sentinel-2 (`sentinel2/` and the downloads folder)

**Source.** Google Cloud's public copy of the Copernicus Sentinel-2 archive, `gcp-public-data-sentinel-2`, fetched
over HTTPS without an account; each file is checked against the size and MD5 the bucket lists, then by SHA-256.

| product | files | bytes |
|---|---|---|
| L1C T33UWP 2023-07-11, all 13 bands and TCI | 14 | 372,359,786 |
| L1C T31TCJ 2024-07-13, all 13 bands and TCI, processing baseline 05.10 | 14 | 721,971,033 |
| L2A T33UWP 2023-07-11, every band at 10, 20 and 60 m with AOT, WVP, SCL and TCI | 36 | 593,175,781 |

Five of the T33UWP L1C bands (B01, B02, B05, B08, TCI) are also part of the general benchmark and gate corpus.

**Licence and attribution.** Copernicus Sentinel data are free and open for any lawful use. Attribution:
"Contains modified Copernicus Sentinel data 2023" (T33UWP) and "... 2024" (T31TCJ); for results computed from the
unmodified files, "Copernicus Sentinel data 2023 / 2024, processed by ESA".

## Medical series (`medical-series/`)

**Source.** Three series from The Cancer Imaging Archive, fetched through its public NBIA API (no account, no data
use agreement), as uncompressed DICOM:

| series | slices | samples | collection, licence |
|---|---|---|---|
| CT, LIDC-IDRI-0001 (chest) | 133 | 512 x 512, signed 16-bit | LIDC-IDRI, CC BY 3.0, doi:10.7937/K9/TCIA.2015.LO9QL9SX |
| MR, UPENN-GBM-00001 perfusion (ep2d_perf) | 900 | 128 x 128, unsigned 12-bit | UPENN-GBM, CC BY 4.0, doi:10.7937/TCIA.709X-DN49 |
| MR, UPENN-GBM-00001 T2 SAG SPACE | 192 | 320 x 256, unsigned 16-bit | UPENN-GBM, CC BY 4.0, doi:10.7937/TCIA.709X-DN49 |

**Made here.** `bench/make_medical.py` reads each slice's pixel data (no DICOM library: a small reader for
uncompressed little-endian files) and encodes it with OpenJPEG 2.5.4's `opj_compress`, once lossless (defaults,
5/3) and once lossy (`-I -r 10`, 9/7), at the precision and signedness of the series (16 bits when a sample lies
outside BitsStored; samples are never clipped). Slices are numbered in InstanceNumber order. 2,450 files.

**Attribution.** As each collection's TCIA page asks (read 2026-12-01), the data citation with its DOI, and the
collection's publication:

- **LIDC-IDRI** (licence CC BY 3.0, https://creativecommons.org/licenses/by/3.0/). Data: Armato III, S. G.,
  McLennan, G., Bidaut, L., et al. (2015). Data From LIDC-IDRI [Data set]. The Cancer Imaging Archive.
  https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX. Publication: Armato SG 3rd, McLennan G, Bidaut L, et al. The Lung
  Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of
  lung nodules on CT scans. Medical Physics 38: 915-931 (2011). https://doi.org/10.1118/1.3528204. The collection
  page also asks publications to acknowledge the National Cancer Institute and the Foundation for the National
  Institutes of Health for the free LIDC/IDRI database (its wording is on the page).
- **UPENN-GBM** (licence CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). Data: Bakas, S., Sako, C., Akbari,
  H., et al. (2021). Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo Glioblastoma (GBM) patients
  from the University of Pennsylvania Health System (UPENN-GBM) (Version 2) [Data set]. The Cancer Imaging Archive.
  https://doi.org/10.7937/TCIA.709X-DN49. Publication: Bakas, S., Sako, C., Akbari, H., et al. The University of
  Pennsylvania glioblastoma (UPenn-GBM) cohort: advanced MRI, clinical, genomics, & radiomics. Scientific Data 9
  (2022). https://doi.org/10.1038/s41597-022-01560-7.
- Both pages refer to TCIA's Data Usage Policy and Restrictions
  (https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/); neither needs a data use agreement.
  The archive itself: Clark K. et al., "The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public
  Information Repository", Journal of Digital Imaging 26(6), 2013.

## Digital libraries and archives

**Library of Congress, "Maps of Cities".** The JP2 of each of the 48 items of this Free to Use set
(`https://www.loc.gov/free-to-use/maps-of-cities/`; the files on `tile.loc.gov`), bird's-eye views and city maps of 4
to 750 megapixels. The Library describes its Free to Use sets as public domain, without known copyright, or cleared
for public use; 47 items carry the Geography and Map Division's line "free to use and reuse unless a Rights Advisory
statement is present" and none has a Rights Advisory, one (a World Digital Library record) says the Library knows of
no restrictions. The Library publishes no file hashes; each file's size is checked against the item's JSON and its
SHA-256 recorded. Credit line: Library of Congress, Geography and Map Division.

**Internet Archive, a book of page images.** "Specimens of borders and ornaments, cuts, and brass rules ..."
(American Type Founders Company, about 1903): `specimensofborde00ameriala_jp2.zip` from
`https://archive.org/download/specimensofborde00ameriala/`, 356 JP2 page images (scanned at 400 ppi), checked against
the Archive's MD5 and SHA-1. The Archive marks it not in copyright in the US (published about 1903). These files,
like the maps, were not made by OpenJPEG (their comment markers name LuraWave for most book pages and Kakadu
for some pages and maps), so they test exactness on other encoders' output.

## DICOM WG04 compression samples (`nema-j2k/`): own table, not in headline claims

**Source.** `ftp://medical.nema.org/MEDICAL/Dicom/DataSets/WG04/compsamples_j2k.tar` (DICOM Working Group 4 sample
images, 2004: CT, MR, mammography, radiography, ultrasound, nuclear medicine, secondary capture, visible light, angiography;
each lossless and lossy JPEG 2000). `tools/dicom_j2k.py` extracts the codestream of each file; 40 codestreams.

**Licence.** None stated. The README describes the set as samples "to test and demonstrate implementation"; neither it
nor anything else found gives terms of use. The files are public and anyone can fetch them, so the results are
reproducible, but they are reported in their own table and do not count in headline claims.

## Conformance and non-regression files (openjpeg-data): gates only

**Source.** `https://github.com/uclouvain/openjpeg-data`, commit 39524bd3a601d90ed8e0177559400d23945f96a9:
`input/conformance` (57 files: the ITU-T T.803 | ISO/IEC 15444-4 conformance codestreams) and `input/nonregression`
(153 files collected from OpenJPEG bug reports).

**Licence.** The repository has no licence file. The conformance codestreams are published by ITU as a free download
(`https://www.itu.int/wftp3/Public/t/testsignal/SpeImage/T803/`); ITU's site terms allow personal, educational and
non-commercial use and require written permission to redistribute. The non-regression files have no stated terms.
Both are used for exactness gates and reported as such; neither counts in headline claims.

## Getting the data and reproducing the results

**Fetch, check and make the data.**

```bash
python bench/fetch_datasets.py --list                       # what each set needs; downloads nothing
python bench/fetch_datasets.py --sets all --opj <opj_compress 2.5.4>
```

- **Download.** Every archive in `bench/sources.json` and every file `bench/datasets.json` lists as `downloaded`
  is fetched from the original source into the downloads folder: `downloads/` next to `bench/`, or
  `$EJ2K_DOWNLOADS`.
- **Check each download.** Each one is checked against its listed size and SHA-256. A file that does not match is
  kept as `<name>.bad` and the run fails.
- **TCIA zips.** The NBIA API builds each zip when asked, so a new zip may differ from ours as a file. It passes
  when every DICOM file in it has the SHA-256 listed in `bench/sources.json`.
- **Unpack and make.** The photos, the openjpeg-data members, the WG04 codestreams and the book's pages are
  unpacked into the data root (`data/` next to `bench/`, or `$EJ2K_DATA`). Then the photo sets and the medical
  series are made with `opj_compress`, built from the OpenJPEG 2.5.4 source with CMake defaults (the codec tools
  are on by default).
- **Check every file.** All 4,061 files are checked against `bench/datasets.json`.
- **Sets.** `--sets open` (the default) takes only the public sets of the headline claims: about 3.3 GB to download. `all` adds
  the WG04, conformance and non-regression files the gates use: 3.8 GB in all.
- **Copies you already have.** `--reuse <folder>` uses copies already on disk, matched by name and size, then
  checked by SHA-256 like a download.

**Made files are deterministic.** On the development machine, every one of the 3,343 made files (893 photo-set
files and 2,450 medical slices) came out with the listed SHA-256 when re-made into an empty folder.
`fetch_datasets.py` with empty data and downloads folders, served from local copies by `--reuse`, produced all
4,061 files equal to the list. Two caveats apply:

- Lossless encodes are integer arithmetic.
- The 9/7 encodes are floating point, so an `opj_compress` built with another compiler (or with FMA contraction)
  may give other bytes for them. The check counts those apart and stops; with `--allow-lossy-differences` they are a
  warning, named in the check's report, and the run goes on. The tests still hold on such bytes, since they compare
  with OpenJPEG on whatever file they read, but the published times were measured on the listed bytes.

**Run every measurement again.**

```bash
python bench/reproduce.py --lib <libopenjp2 2.5.4> [--opj <opj_compress 2.5.4>] [--sets all|open]
                          [--fuzz-cases 10000] [--allow-lossy-differences]
```

It runs, in order (`--stages` picks some):

1. `fetch_datasets.py`.
2. OpenJPEG's own decode of every corpus file (the reference).
3. The identity gate in all 19 modes (Tier-2 on the CPU and the GPU, each Tier-1 kernel forced, both 9/7 column
   kernels, batches, results copied to host, planning as a 2 GB card, and the native mode twice), then the modes
   compared file by file.
4. The fuzzing in eight modes: 1,000 cases each by default; `--fuzz-cases 10000` gives the 80,000 of a published
   release.
5. The concurrency gate.
6. The general benchmark, the batch benchmark and nvJPEG2000's decode paths on five photos.
7. The Sentinel-2 products and large bands.
8. Two products and the book planned as a 2 GB and a 4 GB card (`EJ2K_GPU_MEMORY_MB`: the library budgets as if the
   card were that size, so this runs on any larger card).
9. The DICOM series.
10. The maps and the book.
11. GPU memory used against the library's estimate.
12. The stage profile, and the GPU timeline of this library's kernels when `EJ2K_CUPTI` names NVIDIA's CUPTI library.
13. The cost of forbidding fused multiply-adds in the 9/7 path.
14. The charts, with each chart's values and its PNG's SHA-256.
15. `tools/doc_numbers.py --results <folder> --compare`, which computes every claim of `docs/CLAIMS.md` from the
    run and prints it beside the published value.

Counts of identical files must come out equal; times depend on the machine. nvJPEG2000 is compared when
`bench/nvjpeg2k.py` can load it. A release's results folder (`bench/results/release*/`) is the output folder of this
one command on the machine of `docs/CLAIMS.md`, with the full fuzzing, logs left out and local paths made relative
(`tools/sanitize_results.py`). Two results are not made by it, as both need an older source: the concurrency gate
on the code before its fix (`concurrency_old_code.json` in release 19, `bench/concurrency_gate.py --src <that
code's src folder>`) and the third audit's table-release test on the code before and after its fix
(`r1_old_vs_new.json` in release 20: `test_dropped_tables_are_not_reused_under_a_queued_kernel` from
`tests/test_audit_regressions.py`, called with the `src/` of commit 14d9cd2 (from the private development history, not in the public repository) first on `sys.path`, then with this
one's). The download step has also been run
from the network, with no `--reuse`, into empty folders (`python bench/fetch_datasets.py --sets all`, 2026-12-02):
every download matched its listed size and SHA-256, except the TCIA zips, which the NBIA API builds on request, so
each differed as a file while every DICOM file in it matched; after the unpack and make steps every file of every
set was equal to `bench/datasets.json`. `bench/quick_check.py` is a short check on
synthetic images that needs no data at all.

## Checking a copy

`bench/datasets.json` has one entry per file: `dataset`, `path`, `bytes`, `sha256`, `kind` (downloaded, extracted,
made), `source` (URL, or the script and its input), `licence` and `headline`. A file made on another platform must
have the same SHA-256 as listed; OpenJPEG's 9/7 encoder computes in floating point, so a different compiler may give
different bytes for the lossy encodes, and the check says so when it happens.
