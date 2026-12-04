"""Every number we claim, recomputed from the result it comes from.

python tools/doc_numbers.py            check docs/CLAIMS.md and the README against the results
python tools/doc_numbers.py --print    print each claim's value as computed (to fill in CLAIMS.md at a release)
python tools/doc_numbers.py --write    rewrite the value column of the existing rows of CLAIMS.md from the results
python tools/doc_numbers.py --results <folder> --compare
                                       every claim computed from one folder of results (bench/reproduce.py writes
                                       one), beside the published value; exit 1 if a count of identical files differs

Each claim has an id. docs/CLAIMS.md gives it in a table row that starts `| <id> | <value> |`; this script computes the
value from the JSON the row names (CLAIMS below: one function per id) and fails when the two differ. In README.md and
docs/*.md a number may be tagged `<!--claim:<id>-->`, placed right before it: the number that follows must equal the
claim's value; `<!--claim:<id>#n-->` checks element n of a claim of several values ("a / b / c"). In README.md,
docs/applications/ and the white paper every measured number (a value with a unit, or a decimal) must be tagged, sit
in a generated table (readme_tables.py, wg04_table.py), lie inside `<!--historical:...-->` ... `<!--/historical-->`
(a measurement of an earlier step, named there), or be listed in NOT_CLAIMS (not a measurement).
"""
import json
import os
import re
import statistics
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(ROOT, "bench", "results")
G, N = "exact-gpu-jpeg2000", "nvJPEG2000"
A = "exact-gpu-jpeg2000, decode()"      # as users call it: the route it picks, its own overhead included
GH, NH = "exact-gpu-jpeg2000, decode(), to host", "nvJPEG2000, to host"


WG04_SETS = ("medical", "medical-lossy")        # NEMA WG04 samples: licence not stated (docs/DATASETS.md)


def bench(rel, part="all"):
    """part: "all", "open" (the sets of openly licensed sources) or "wg04"."""
    fs = json.load(open(os.path.join(RES, rel, "bench.json")))["files"]
    if part == "open":
        fs = [f for f in fs if f["set"] not in WG04_SETS]
    elif part == "wg04":
        fs = [f for f in fs if f["set"] in WG04_SETS]
    return {(f["set"], f["file"]): f["decoders"] for f in fs}


def ms(rel, key, dec):
    return round(bench(rel)[key][dec]["ms"], 1)


def identical(rel, part="all"):
    b = bench(rel, part)
    n = sum(1 for d in b.values() if d.get(G, {}).get("identical") is True)
    return f"{n}/{len(b)}"


def nvj_paths_how(rel):
    """File name -> (ms, path) of nvJPEG2000's fastest path for the files bench/nvj_paths.py measured in the release
    (nvjpeg2kDecode, nvjpeg2kDecodeImage, nvjpeg2kDecodeTile on the thread counts it lists); {} if it has none."""
    p = os.path.join(RES, rel, "nvj_paths.json")
    if not os.path.isfile(p):
        return {}
    out = {}
    for r in json.load(open(p))["files"]:
        timed = [(v["ms"], k) for k, v in r["paths"].items() if "ms" in v]
        if timed:
            out[os.path.basename(r["file"])] = min(timed)
    return out


def nvj_paths_best(rel):
    """File name -> nvJPEG2000's fastest path, ms (nvj_paths_how without the path's name)."""
    return {k: v[0] for k, v in nvj_paths_how(rel).items()}


def path_words(path):
    """bench/nvj_paths.py's path name in words, for tables and charts."""
    if path.startswith("tiles_"):
        return f"tile by tile on {path.split('_')[1]} threads"
    return {"decode": "nvjpeg2kDecode", "decode_image": "nvjpeg2kDecodeImage"}.get(path, path)


def nvj_how(rel, key, d):
    """nvJPEG2000's time for one benchmark file and how it was decoded: (ms, words); its fastest measured path when
    bench/nvj_paths.py measured the file and that was faster than bench.py's nvjpeg2kDecode."""
    best = nvj_paths_how(rel).get(key[1])
    if best and best[0] < d[N]["ms"]:
        return best[0], path_words(best[1])
    return d[N]["ms"], "nvjpeg2kDecode"


def nvj_ms(rel, key, d):
    """nvJPEG2000's time for one benchmark file: bench.py's (nvjpeg2kDecode), or its fastest measured path if lower."""
    return nvj_how(rel, key, d)[0]


def won(rel, part="all", dec=A):
    """Files on which decode() (or dec) is faster than nvJPEG2000 (its fastest measured path), of those both decoded."""
    b = bench(rel, part)
    both = [(k, d) for k, d in b.items() if "ms" in d.get(dec, {}) and "ms" in d.get(N, {})]
    return f"{sum(d[dec]['ms'] < nvj_ms(rel, k, d) for k, d in both)}/{len(both)}"


def median_ratio(rel, part="all", dec=A):
    b = bench(rel, part)
    return round(statistics.median(d[dec]["ms"] / nvj_ms(rel, k, d) for k, d in b.items() if "ms" in d.get(dec, {})
                                   and "ms" in d.get(N, {})), 3)


LOSSY_SETS = ("sizes-lossy", "bpp-lossy", "ladder-Y-rgb8", "medical-lossy")


def median_by_coding(rel, part="open", dec=A):
    """decode()'s time over nvJPEG2000's (its fastest measured path), median over the lossless files / the lossy ones."""
    b = bench(rel, part)
    r = {k: d[dec]["ms"] / nvj_ms(rel, k, d) for k, d in b.items() if "ms" in d.get(dec, {}) and "ms" in d.get(N, {})}
    return (round(statistics.median(v for k, v in r.items() if k[0] not in LOSSY_SETS), 3),
            round(statistics.median(v for k, v in r.items() if k[0] in LOSSY_SETS), 3))


def won_close(rel, part="open", dec=A, margin=0.05):
    """Files decode() wins by less than `margin` (its time over 1 - margin of nvJPEG2000's) / all its wins, as a
    count and a count."""
    b = bench(rel, part)
    wins = [d[dec]["ms"] / nvj_ms(rel, k, d) for k, d in b.items() if "ms" in d.get(dec, {}) and "ms" in d.get(N, {})
            and d[dec]["ms"] < nvj_ms(rel, k, d)]
    return sum(w > 1 - margin for w in wins), len(wins)


def gate(path):
    g = json.load(open(os.path.join(ROOT, path)))
    files = g["files"]
    bad = sum(f["status"] in ("DIFFERENT", "CRASH", "GPU-decoded-but-OpenJPEG-failed") for f in files)
    ident = sum(f["status"] == "identical" for f in files)
    return f"{ident} identical, {len(files) - ident - bad} declined, {bad} failures of {len(files)}"


R19 = "release19_20261201"       # release 19: only the old-code concurrency run (and its run.json) is kept
R20 = "release20_20261201"       # bench/reproduce.py's whole chain on commit 8592974, in one folder
R21 = "release21_20261202"       # version 0.1.0's source: the identity stages only (fetch check, survey, gates, fuzz,
                                 # concurrency); the times and every other claim are release 20's
CURRENT = R20                    # the release the docs describe
SAT = MED = CURRENT              # the satellite, medical and heritage results are in the release folder too


def gates(rel=None):
    """The release's gate round (gates_round*.json, tools: bench/gate.py in every mode): files / identical / declined /
    different or failed / modes."""
    import glob
    p = sorted(glob.glob(os.path.join(RES, rel or CURRENT, "gates_round*.json")))[-1]
    g = json.load(open(p))
    nat = g["modes"]["native"]
    st = nat["by_status"]
    ident, decl = st.get("identical", 0), st.get("declined", 0)
    bad = sum(sum(v for k, v in m["by_status"].items() if k not in ("identical", "declined")) + m["regressions"]
              for m in g["modes"].values())
    return nat["files"], ident, decl, bad, len(g["modes"])


def gates_2gb():
    """The gate mode planning as a 2 GB card (EJ2K_GPU_MEMORY_MB=2048), one file at a time: identical / declined (more
    large files go to OpenJPEG than on the full card)."""
    import glob
    g = json.load(open(sorted(glob.glob(os.path.join(RES, CURRENT, "gates_round*.json")))[-1]))
    st = g["modes"]["cap2g"]["by_status"]
    return st.get("identical", 0), st.get("declined", 0)


def fuzz(rel=None):
    """The release's fuzzing (bench/fuzz.py, every run of the round): cases / findings."""
    import glob
    g = json.load(open(sorted(glob.glob(os.path.join(RES, rel or CURRENT, "gates_round*.json")))[-1]))
    return g["fuzz"]["cases"], g["fuzz"]["findings"]


def concurrency(rel=None):
    """bench/concurrency_gate.py in the release: decodes from 4 threads at once / different or failed."""
    c = json.load(open(os.path.join(RES, rel or CURRENT, "concurrency.json")))
    return c["decodes"], c["failures"]


def concurrency_old():
    """The same concurrency gate on the code before the fix (the Tier-1 queue counter shared by all launches):
    decodes / different or failed."""
    c = json.load(open(os.path.join(RES, R19, "concurrency_old_code.json")))    # (the old code: measured once)
    return c["decodes"], c["failures"]


def concurrency_streams(rel=None):
    """The concurrency gate with one CUDA stream per thread while another thread keeps dropping the cached GPU tables
    (--streams --drop-tables): decodes / different or failed / table drops during the run."""
    c = json.load(open(os.path.join(RES, rel or CURRENT, "concurrency_streams.json")))
    return c["decodes"], c["failures"], c["table_drops"]


def source_vs_r20():
    """Release 21's source against release 20's (source_vs_release20.json in release 21): the files compared / those
    that differ. Each side's lines must hash to the source id its run.json records."""
    import hashlib
    d = json.load(open(os.path.join(RES, R21, "source_vs_release20.json")))
    for side, rel in (("release20", R20), ("release21", R21)):
        lines = d[side]["source_lines"]
        sid = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
        if sid != json.load(open(os.path.join(RES, rel, "run.json")))["source_id"]:
            raise ValueError(f"{side}'s lines do not hash to its run.json source_id")
    old = dict(x.split(" ") for x in d["release20"]["source_lines"])
    new = dict(x.split(" ") for x in d["release21"]["source_lines"])
    differ = sorted(p for p in set(old) | set(new) if old.get(p) != new.get(p))
    if differ != d["differ"]:
        raise ValueError(f"differ: {differ} != {d['differ']}")
    return len(set(old) | set(new)), len(differ)


def r1_old_new():
    """R1 (tables dropped under a queued kernel), the deterministic test run three times on the code before the fix and
    three times on the fixed code (r1_old_vs_new.json, round 29): wrong runs on the old code / on the new code / runs
    on each."""
    r = json.load(open(os.path.join(RES, R20, "r1_old_vs_new.json")))
    o, n = r["test_old_code"], r["test_new_code"]
    assert len(o["runs"]) == len(n["runs"])
    return o["failed"], n["failed"], len(o["runs"])


def declined_opj_rejects():
    """Of the files the gate declined (native mode), how many OpenJPEG itself rejects (survey.json: ok false)."""
    import glob
    g = json.load(open(sorted(glob.glob(os.path.join(RES, CURRENT, "gates_round*.json")))[-1]))
    survey = {f["file"]: f["ok"] for f in json.load(open(os.path.join(RES, CURRENT, "survey.json")))["files"]}
    dec = [f["file"] for f in g["native_files"] if f["status"] == "declined"]
    return f"{sum(survey.get(k) is False for k in dec)}/{len(dec)}"


def nvj_single_tile_spread():
    """Single-tile photos: how far nvjpeg2kDecode was above nvJPEG2000's fastest path, at most, in %."""
    fs = json.load(open(os.path.join(RES, CURRENT, "nvj_paths_photos.json")))["files"]
    return round(max(100 * (r["paths"]["decode"]["ms"] / min(v["ms"] for v in r["paths"].values() if "ms" in v) - 1)
                     for r in fs), 1)


def photo(key):
    """One photo, ms: decode() / nvJPEG2000 / OpenJPEG on 8 threads."""
    d = bench(CURRENT)[key]
    return round(d[A]["ms"], 1), round(d[N]["ms"], 1), round(d["OpenJPEG, 8 threads"]["ms"], 1)


def route_totals():
    """All benchmark files one at a time, summed, ms: decode() choosing / always the fastest of the GPU route,
    OpenJPEG on 8 threads and on 1 / always the GPU route."""
    fs = json.load(open(os.path.join(RES, CURRENT, "bench.json")))["files"]
    a = b = g = 0.0
    for f in fs:
        d = f["decoders"]
        a += d[A]["ms"]
        b += min(d[k]["ms"] for k in (G, "OpenJPEG, 8 threads", "OpenJPEG, 1 thread") if "ms" in d.get(k, {}))
        g += d[G]["ms"] if "ms" in d.get(G, {}) else d[A]["ms"]     # (a file the GPU declines: decode()'s route)
    return round(a), round(b), round(g)


def route_per_file():
    """Every benchmark file one at a time, each time over the fastest of the three routes on that file: decode()
    choosing, mean / worst; always the GPU route, mean / worst."""
    fs = json.load(open(os.path.join(RES, CURRENT, "bench.json")))["files"]
    ra, rg = [], []
    for f in fs:
        d = f["decoders"]
        a = d[A]["ms"]
        b = min(d[k]["ms"] for k in (G, "OpenJPEG, 8 threads", "OpenJPEG, 1 thread") if "ms" in d.get(k, {}))
        g = d[G]["ms"] if "ms" in d.get(G, {}) else a
        ra.append(a / b)
        rg.append(g / b)
    return (round(sum(ra) / len(ra), 3), round(max(ra), 2), round(sum(rg) / len(rg), 3), round(max(rg), 2))


def card(tag, to_host=False):
    """A whole product planned as a 2 GB and as a 4 GB card (EJ2K_GPU_MEMORY_MB), one decode_batch call, seconds
    (to_host: decode_batch(..., to_host=True), each result copied out as it is done)."""
    out = []
    for cap in (2048, 4096):
        o = json.load(open(os.path.join(RES, CURRENT, "cards", f"cap{cap}_{'tohost_' if to_host else ''}{tag}.json")))
        out.append(round(o["ours_batch_s"], 2))
    return tuple(out)


def maps_nvj_range():
    """The maps nvJPEG2000 decoded: its time over ours, lowest / highest."""
    o = {r["file"]: r for r in her("maps_ours.json")}
    r = [n["nvj_ms"] / o[n["file"]]["decode_ms"] for n in her("maps_nvj.json") if "nvj_ms" in n]
    return round(min(r), 1), round(max(r), 1)


def maps_vs_opj():
    """The maps decode() took to the GPU: OpenJPEG on all CPU threads over decode(), lowest / median / highest."""
    r = [m["openjpeg_all_threads_ms"] / m["decode_ms"] for m in her("maps_ours.json")
         if m.get("route") == "gpu" and m.get("openjpeg_all_threads_ms")]
    return round(min(r), 1), round(statistics.median(r), 1), round(max(r), 1)


def map_largest_measured():
    """The largest map OpenJPEG was also timed on, seconds: decode() / OpenJPEG on all CPU threads, and the route."""
    rows = [r for r in her("maps_ours.json") if r.get("openjpeg_all_threads_ms")]
    r = max(rows, key=lambda r: r.get("mp", 0))
    return round(r["decode_ms"] / 1e3, 2), round(r["openjpeg_all_threads_ms"] / 1e3, 2), r.get("route", "?")


def opj_series(name):
    """Slices per second for a whole series on OpenJPEG: a pool of all CPU threads, one slice and one thread each."""
    rows = {r["dir"].replace("\\", "/").split("medical-series/")[-1]: r
            for r in json.load(open(os.path.join(RES, MED, "series_ours.json")))}
    return round(rows[name]["openjpeg_pool_ips"])


def one_slice(name):
    """One slice alone, ms: ours (decode_gpu) / nvJPEG2000, median of 21 (bench/nvj_series.py)."""
    ours = {r["dir"]: r for r in json.load(open(os.path.join(RES, MED, "ours_series.json")))}
    nv = {r["dir"]: r for r in json.load(open(os.path.join(RES, MED, "nvj_series.json")))}
    return round(ours[name]["ours_one_slice_ms"], 1), round(nv[name]["nvj_one_slice_ms"], 1)


def checked(name):
    """One large image, ms: ours (decode_gpu, bench/nvj_check.py) / nvJPEG2000's fastest path measured
    (bench/nvj_paths.py: nvjpeg2kDecode, nvjpeg2kDecodeImage, or nvjpeg2kDecodeTile on 1 to 16 threads) / its single
    nvjpeg2kDecode call."""
    ours = {os.path.basename(r["file"]): r for r in json.load(open(os.path.join(RES, SAT, "ours_check.json")))}
    paths = {os.path.basename(r["file"]): r for r in json.load(open(os.path.join(RES, SAT, "nvj_paths.json")))["files"]}
    best = min(v["ms"] for v in paths[name]["paths"].values() if "ms" in v)
    return round(ours[name]["ours_ms"], 1), round(best, 1), round(paths[name]["paths"]["decode"]["ms"], 1)


def nvj_tile_gain():
    """The multi-tile satellite files: nvJPEG2000's single nvjpeg2kDecode call over its fastest path, lowest / highest."""
    fs = json.load(open(os.path.join(RES, SAT, "nvj_paths.json")))["files"]
    r = [f["paths"]["decode"]["ms"] / min(v["ms"] for v in f["paths"].values() if "ms" in v) for f in fs]
    return round(min(r), 1), round(max(r), 1)


S2_PRODUCTS = ("sentinel2-T31TCJ-20240713-L1C", "sentinel2-T33UWP-20230711-L1C", "sentinel2-T33UWP-20230711-L2A_R10m",
               "sentinel2-T33UWP-20230711-L2A_R20m", "sentinel2-T33UWP-20230711-L2A_R60m")


def s2_identical():
    """Every file of the five product batches (bench/tile_batch.py): identical to OpenJPEG / all, and on the GPU / all."""
    ident = gpu = n = 0
    for tag in S2_PRODUCTS:
        o = json.load(open(os.path.join(RES, CURRENT, f"sat_batch_ours_{tag}.json")))
        ident += sum(bool(x) for x in o["identical"])
        gpu += sum(r == "gpu" for r in o["routes"])
        n += len(o["files"])
    return f"{ident}/{n}", f"{gpu}/{n}"


OPJ_MODES = {"openjpeg_pool_s": "all CPU threads, one file and one thread each",
             "openjpeg_all_threads_each_s": "all CPU threads on each file in turn"}


def batch_how(o, n):
    """bench/tile_batch.py results of one folder (ours o, nvJPEG2000 n): nvJPEG2000's fastest measured way and
    OpenJPEG's faster mode, each as (seconds, words)."""
    nv = min((v["s"], k) for k, v in n.items() if k.startswith("nvj_") and k.endswith("_threads"))
    k = nv[1][len("nvj_"):-len("_threads")]
    nv_words = (f"each file tile by tile on {k[4:]} threads" if k.startswith("tile") else
                f"files spread over {k} worker thread{'s' if k != '1' else ''}")
    op = min((o[m], m) for m in OPJ_MODES if m in o)
    return (nv[0], nv_words), (op[0], OPJ_MODES[op[1]])


def product_how(tag):
    o = json.load(open(os.path.join(RES, CURRENT, f"sat_batch_ours_{tag}.json")))
    n = json.load(open(os.path.join(RES, CURRENT, f"sat_batch_nvj_{tag}.json")))
    return o, batch_how(o, n)


def product(tag):
    """A whole Sentinel-2 product, seconds: ours (one decode_batch call) / nvJPEG2000 at its fastest measured way (the
    bands over worker threads, or each band tile by tile) / OpenJPEG in its faster mode (a pool of all CPU threads with
    one band each, or all threads on each band in turn), from bench/tile_batch.py in the release."""
    o, ((nv, _), (op, _)) = product_how(tag)
    return round(o["ours_batch_s"], 2), round(nv, 2), round(op, 2)


HER = CURRENT
FMAD = "fmad_20261201"           # before bench/reproduce.py had an fmad stage (the release 17 source)


def own(name, fallback):
    """The current release's result file `name`, or the one in folder `fallback` when the release has none."""
    p = os.path.join(RES, CURRENT, name)
    return p if os.path.isfile(p) else os.path.join(RES, fallback, name)


BIG = "bigcards_20261204"         # RTX 5090 and A100 rentals: the development build's fmad_cost runs (run.json)
BIG_FILES = ("ladder/ladder-Y-rgb8/big_building.j2k", "sizes/Y-rgb8/16MP.j2k", "sizes/Y-rgb8/4MP.j2k")


def fmad_runs(folder=None):
    p = os.path.join(RES, folder, "fmad_cost.json") if folder else own("fmad_cost.json", FMAD)
    return json.load(open(p))["runs"]


def fmad_cost(name, folder=None):
    """Lossy decode, ms (median of the runs): the shipped build / --fmad=true alone (the same arithmetic: a control) /
    fused multiply-adds allowed, and whether that last build's samples were still OpenJPEG's ("off by n" if not)."""
    import statistics as st
    runs = fmad_runs(folder)
    t, diff = {}, 0
    for r in runs:
        for f in r["files"]:
            if f["file"].replace("\\", "/").endswith(name):
                t.setdefault(r["variant"], []).append(f["ms"])
                if r["variant"] == "fmad_ops":
                    diff = max(diff, f["max_diff"])
    return (round(st.median(t["exact"]), 1), round(st.median(t["fmad"]), 1), round(st.median(t["fmad_ops"]), 1),
            f"off by {diff}" if diff else "identical")


def fmad_spread(name, folder=None):
    """The file of fmad_cost(name) whose fused build's median moved more than the control's: the shipped build's own
    runs, fastest / slowest (ms), and the summed time of the 9/7 kernels (ms, median of the runs), shipped / fused."""
    import statistics as st
    runs = fmad_runs(folder)
    t, k = {}, {}
    for r in runs:
        for f in r["files"]:
            if f["file"].replace("\\", "/").endswith(name):
                t.setdefault(r["variant"], []).append(f["ms"])
                k.setdefault(r["variant"], []).append(sum(v for n, v in f["kernels_ms"].items() if "97" in n))
    return (round(min(t["exact"]), 1), round(max(t["exact"]), 1), round(st.median(k["exact"]), 2),
            round(st.median(k["fmad_ops"]), 2))


def fmad_bigcards():
    """RTX 5090 and A100, the three lossy files each: the largest difference between the shipped and the fused build's
    summed 9/7 kernel time (ms, medians) / the file and card pairs whose fused whole-decode median lies inside the
    shipped build's own fastest-to-slowest runs / the pairs."""
    import statistics as st
    worst, inside, pairs = 0.0, 0, 0
    for card in ("rtx5090", "a100"):
        for name in BIG_FILES:
            t, k = {}, {}
            for r in fmad_runs(f"{BIG}/{card}"):
                for f in r["files"]:
                    if f["file"].replace("\\", "/").endswith(name):
                        t.setdefault(r["variant"], []).append(f["ms"])
                        k.setdefault(r["variant"], []).append(sum(v for n, v in f["kernels_ms"].items() if "97" in n))
            worst = max(worst, abs(st.median(k["exact"]) - st.median(k["fmad_ops"])))
            inside += min(t["exact"]) <= st.median(t["fmad_ops"]) <= max(t["exact"])
            pairs += 1
    return round(worst, 2), inside, pairs


def her(name):
    return json.load(open(os.path.join(RES, HER, name)))


def maps_identical():
    rows = [r for r in her("maps_ours.json") if r.get("identical") is not None]
    return f"{sum(bool(r['identical']) for r in rows)}/{len(rows)}"


def maps_gpu():
    rows = her("maps_ours.json")
    return f"{sum(r.get('route') == 'gpu' for r in rows)}/{len(rows)}"


def map_vs_opj(name):
    r = next(r for r in her("maps_ours.json") if r["file"] == name)
    return round(r["decode_ms"], 1), round(r["openjpeg_all_threads_ms"], 1)


def maps_nvj():
    rows = her("maps_nvj.json")
    return f"{sum('nvj_ms' in r for r in rows)}/{len(rows)}"


def map_vs_nvj(name):
    o = next(r for r in her("maps_ours.json") if r["file"] == name)
    n = next(r for r in her("maps_nvj.json") if r["file"] == name)
    return round(o["decode_ms"], 1), round(n["nvj_ms"], 1)


def book():
    o, n = her("book_ours.json"), her("book_nvj.json")
    pages = len(o["files"])
    (nv, _), (op, _) = batch_how(o, n)
    return round(pages / o["ours_batch_s"], 1), round(pages / nv, 1), round(pages / op, 1)


def book_2gb():
    """The book planned as a 2 GB card (EJ2K_GPU_MEMORY_MB=2048, cards/cap2048_book.json): pages identical / pages
    decoded on the GPU / pages per second."""
    o = json.load(open(os.path.join(RES, CURRENT, "cards", "cap2048_book.json")))
    return (sum(o["identical"]), sum(r == "gpu" for r in o["routes"]),
            round(len(o["files"]) / o["ours_batch_s"], 1))


def book_identical():
    o = her("book_ours.json")
    return f"{sum(o['identical'])}/{len(o['identical'])}"


def markers_open():
    """nvJPEG2000 on the corpus's own encodes: files with SOP and EPH it rejected / files without them it decoded."""
    f = her("nvj_markers_open.json")["files"]
    rej = sum(r["sop"] and r["eph"] and r["nvjpeg2k"] != "decoded" for r in f)
    dec = sum(not r["sop"] and not r["eph"] and r["nvjpeg2k"] == "decoded" for r in f)
    return f"{rej}/{sum(r['sop'] and r['eph'] for r in f)}", f"{dec}/{sum(not r['sop'] and not r['eph'] for r in f)}"


def nvj_exact(kind):
    """nvJPEG2000 files identical to OpenJPEG in the release benchmark: lossless / lossy, open set or WG04."""
    fs = json.load(open(os.path.join(RES, CURRENT, "bench.json")))["files"]
    wg = ("medical", "medical-lossy")
    fs = [f for f in fs if (f["set"] in wg) == (kind == "wg04") and "identical" in f["decoders"].get(N, {})]
    lossy = ("sizes-lossy", "ladder-Y-rgb8", "medical-lossy", "bpp-lossy")
    out = []
    for want in (False, True):
        rows = [f for f in fs if (f["set"] in lossy) == want]
        out.append(f"{sum(f['decoders'][N]['identical'] is True for f in rows)}/{len(rows)}")
    return tuple(out)


def series(name):
    """Slices per second for a whole series: ours (decode_batch) / nvJPEG2000's best of 1-16 worker threads."""
    ours = {r["dir"]: r for r in json.load(open(os.path.join(RES, MED, "ours_series.json")))}
    nv = {r["dir"]: r for r in json.load(open(os.path.join(RES, MED, "nvj_series.json")))}
    best = max(v["ips"] for k, v in nv[name].items() if k.startswith("nvj_") and k.endswith("_threads"))
    return round(ours[name]["ours_batch_ips"]), round(best, 1)
CLAIMS = {
    "exact-open": lambda: identical(CURRENT, "open"),
    "won-open": lambda: won(CURRENT, "open"),
    "median-vs-nvj-open-by-coding": lambda: median_by_coding(CURRENT),
    "won-open-close": lambda: won_close(CURRENT),
    "gates-2gb": gates_2gb,
    "median-vs-nvj-open": lambda: median_ratio(CURRENT, "open"),
    "exact-wg04": lambda: identical(CURRENT, "wg04"),
    "won-wg04": lambda: won(CURRENT, "wg04"),
    "won-open-gpu-route": lambda: won(CURRENT, "open", G),
    "median-vs-nvj-open-gpu-route": lambda: median_ratio(CURRENT, "open", G),
    "lossy-39mp-gpu": lambda: (ms(CURRENT, ("ladder-Y-rgb8", "big_building.j2k"), G),
                               ms(CURRENT, ("ladder-Y-rgb8", "big_building.j2k"), N)),
    "lossless-16mp-gpu": lambda: (ms(CURRENT, ("sizes", "16MP.j2k"), G), ms(CURRENT, ("sizes", "16MP.j2k"), N)),
    "lossless-39mp-gpu": lambda: (ms(CURRENT, ("ladder-L-rgb8", "big_building.j2k"), G),
                                  ms(CURRENT, ("ladder-L-rgb8", "big_building.j2k"), N)),
    "lossy-39mp-host": lambda: (ms(CURRENT, ("ladder-Y-rgb8", "big_building.j2k"), GH),
                                ms(CURRENT, ("ladder-Y-rgb8", "big_building.j2k"), NH)),
    "s2-b01-gpu": lambda: checked("T33UWP_20230711T094549_B01.jp2"),
    "s2-b05-gpu": lambda: checked("T33UWP_20230711T094549_B05.jp2"),
    "series-ct-lossless": lambda: series("ct-lidc0001/L"),
    "series-mr-t2-lossless": lambda: series("mr-upenn-t2/L"),
    "series-mr-perf-lossless": lambda: series("mr-upenn-perf/L"),
    "s2-b02-checked": lambda: checked("T33UWP_20230711T094549_B02.jp2"),
    "s2-t31tcj-b02-checked": lambda: checked("T31TCJ_20240713T104619_B02.jp2"),
    "s2-tci-checked": lambda: checked("T33UWP_20230711T094549_TCI.jp2"),
    "series-ct-lossy": lambda: series("ct-lidc0001/Y"),
    "series-mr-t2-lossy": lambda: series("mr-upenn-t2/Y"),
    "series-mr-perf-lossy": lambda: series("mr-upenn-perf/Y"),
    "series-ct-lossless-opj": lambda: opj_series("ct-lidc0001/L"),
    "series-mr-t2-lossless-opj": lambda: opj_series("mr-upenn-t2/L"),
    "series-mr-perf-lossless-opj": lambda: opj_series("mr-upenn-perf/L"),
    "slice-ct-lossless": lambda: one_slice("ct-lidc0001/L"),
    "slice-mr-perf-lossless": lambda: one_slice("mr-upenn-perf/L"),
    "s2-product-t31tcj": lambda: product("sentinel2-T31TCJ-20240713-L1C"),
    "s2-product-l2a-20m": lambda: product("sentinel2-T33UWP-20230711-L2A_R20m"),
    "s2-product-l2a-60m": lambda: product("sentinel2-T33UWP-20230711-L2A_R60m"),
    "heritage-maps-identical": maps_identical,
    "heritage-maps-gpu": maps_gpu,
    "heritage-map-39mp": lambda: map_vs_opj("pm001066.jp2"),
    "heritage-maps-nvj": maps_nvj,
    "heritage-map-nvj-100mp": lambda: map_vs_nvj("pm001102.jp2"),
    "heritage-book-identical": book_identical,
    "heritage-book": book,
    "heritage-book-2gb": book_2gb,
    "nvj-sop-eph-open": markers_open,
    "nvj-exact-open": lambda: nvj_exact("open"),
    "nvj-exact-wg04": lambda: nvj_exact("wg04"),
    "exact-cost-39mp": lambda: fmad_cost("ladder/ladder-Y-rgb8/big_building.j2k"),
    "exact-cost-4mp": lambda: fmad_cost("sizes/Y-rgb8/4MP.j2k"),
    "exact-cost-16mp": lambda: fmad_cost("sizes/Y-rgb8/16MP.j2k"),
    "exact-cost-16mp-spread": lambda: fmad_spread("sizes/Y-rgb8/16MP.j2k"),
    "exact-cost-5090-39mp": lambda: fmad_cost(BIG_FILES[0], f"{BIG}/rtx5090"),
    "exact-cost-5090-16mp": lambda: fmad_cost(BIG_FILES[1], f"{BIG}/rtx5090"),
    "exact-cost-5090-4mp": lambda: fmad_cost(BIG_FILES[2], f"{BIG}/rtx5090"),
    "exact-cost-5090-39mp-spread": lambda: fmad_spread(BIG_FILES[0], f"{BIG}/rtx5090"),
    "exact-cost-a100-39mp": lambda: fmad_cost(BIG_FILES[0], f"{BIG}/a100"),
    "exact-cost-a100-16mp": lambda: fmad_cost(BIG_FILES[1], f"{BIG}/a100"),
    "exact-cost-a100-4mp": lambda: fmad_cost(BIG_FILES[2], f"{BIG}/a100"),
    "exact-cost-a100-39mp-spread": lambda: fmad_spread(BIG_FILES[0], f"{BIG}/a100"),
    "exact-cost-bigcards": fmad_bigcards,
    "lossy-16mp-host": lambda: (ms(CURRENT, ("sizes-lossy", "16MP.j2k"), GH), ms(CURRENT, ("sizes-lossy", "16MP.j2k"), NH)),
    "gates": gates,
    "fuzz": fuzz,
    "concurrency": concurrency,
    "route-totals": route_totals,
    "route-per-file": route_per_file,
    "s2-product-t33uwp-l1c": lambda: product("sentinel2-T33UWP-20230711-L1C"),
    "s2-product-l2a-10m": lambda: product("sentinel2-T33UWP-20230711-L2A_R10m"),
    "s2-cards-t31tcj": lambda: card("sentinel2-T31TCJ-20240713-L1C"),
    "s2-cards-l2a-20m": lambda: card("sentinel2-T33UWP-20230711-L2A_R20m"),
    "series-ct-lossy-opj": lambda: opj_series("ct-lidc0001/Y"),
    "series-mr-t2-lossy-opj": lambda: opj_series("mr-upenn-t2/Y"),
    "series-mr-perf-lossy-opj": lambda: opj_series("mr-upenn-perf/Y"),
    "heritage-maps-nvj-range": maps_nvj_range,
    "heritage-map-largest": map_largest_measured,
    "heritage-maps-vs-opj": maps_vs_opj,
    "s2-cards-l2a-20m-tohost": lambda: card("sentinel2-T33UWP-20230711-L2A_R20m", to_host=True),
    "s2-b08-checked": lambda: checked("T33UWP_20230711T094549_B08.jp2"),
    "s2-l2a-b02-checked": lambda: checked("T33UWP_20230711T094549_B02_10m.jp2"),
    "s2-nvj-tile-gain": nvj_tile_gain,
    "s2-identical": s2_identical,
    "concurrency-old-code": concurrency_old,
    "concurrency-streams": concurrency_streams,
    "r1-old-new": r1_old_new,
    "declined-opj-rejects": declined_opj_rejects,
    "nvj-paths-single-tile": nvj_single_tile_spread,
    "photo-39mp-lossless": lambda: photo(("ladder-L-rgb8", "big_building.j2k")),
    "photo-39mp-lossy": lambda: photo(("ladder-Y-rgb8", "big_building.j2k")),
    "source-v010": source_vs_r20,
    "gates-v010": lambda: gates(R21),
    "fuzz-v010": lambda: fuzz(R21),
    "concurrency-v010": lambda: concurrency(R21),
    "concurrency-streams-v010": lambda: concurrency_streams(R21),
}


def charts_check():
    """The charts in docs/images must be the release's (bench/charts.py records each PNG's SHA-256 and bars in
    <release>/charts/values.json), and every recorded bar must equal the value the claims and tables use."""
    import hashlib
    p = os.path.join(RES, CURRENT, "charts", "values.json")
    if not os.path.isfile(p):
        return [f"{CURRENT} has no charts/values.json (bench/charts.py --release ... writes it)"]
    v = json.load(open(p))
    bad, b = [], bench(CURRENT)
    for name, c in v["charts"].items():
        img = os.path.join(ROOT, "docs", "images", name)
        if not os.path.isfile(img):
            bad.append(f"docs/images/{name}: missing (the release has it)")
        elif hashlib.sha256(open(img, "rb").read()).hexdigest() != c["sha256"]:
            bad.append(f"docs/images/{name} is not {CURRENT}'s chart (copy it from the release's charts/)")
        for bar in c["bars"]:
            if "file" in bar:
                d = b[(bar["set"], bar["file"])]
                want = nvj_ms(CURRENT, (bar["set"], bar["file"]), d) if bar["decoder"] == N else d[bar["decoder"]]["ms"]
                got = bar["ms"]
            elif "product" in bar:
                o, ((nv, _), (op, _)) = product_how(bar["product"])
                want = {"product ours": o["ours_batch_s"], "product nvj": nv}.get(bar["decoder"], op)
                got = bar["s"]
            else:
                continue
            if abs(got - want) > 1e-9 * max(1.0, abs(want)):
                bad.append(f"docs/images/{name}: {bar} but the claims use {want}")
    imgs = {f for f in os.listdir(os.path.join(ROOT, "docs", "images")) if f.endswith(".png")}
    for f in sorted(imgs - set(v["charts"])):
        bad.append(f"docs/images/{f}: not a chart of {CURRENT}")
    return bad


def DOCS():
    """README.md and every Markdown file under docs/ (relative paths)."""
    out = ["README.md"]
    for root, _, fs in os.walk(os.path.join(ROOT, "docs")):
        out += [os.path.relpath(os.path.join(root, f), ROOT) for f in sorted(fs) if f.endswith(".md")]
    return out


def fmt(v):
    if isinstance(v, tuple):
        return " / ".join(fmt(x) for x in v)
    return f"{v:g}" if isinstance(v, float) else str(v)


COUNTS = ("exact-open", "exact-wg04", "heritage-maps-identical", "heritage-book-identical")   # must not change


def use_results(folder):
    """Compute every claim from one folder holding all the result files (as bench/reproduce.py writes them)."""
    global RES, CURRENT, SAT, MED, HER
    folder = os.path.abspath(folder)
    RES, name = os.path.dirname(folder), os.path.basename(folder)
    CURRENT = SAT = MED = HER = name


def compare():
    text = open(os.path.join(ROOT, "docs", "CLAIMS.md"), encoding="utf-8").read()
    rows = dict(re.findall(r"^\| `?([a-z0-9-]+)`? \| ([^|]+?) \|", text, re.M))
    print(f"| claim | published (docs/CLAIMS.md) | this run ({os.path.join(RES, CURRENT)}) |")
    print("|---|---|---|")
    bad = 0
    for k, f in CLAIMS.items():
        try:
            v = fmt(f())
        except (OSError, KeyError, ValueError, StopIteration) as e:
            v = f"not measured ({type(e).__name__}: {str(e)[:80]})"
        pub = rows.get(k, "?").strip()
        flag = ""
        if k in COUNTS and v != pub:
            flag, bad = " **differs**", bad + 1
        print(f"| {k} | {pub} | {v}{flag} |")
    print(f"\n{len(CLAIMS)} claims; counts of identical files that differ: {bad}. Times depend on the machine; "
          f"docs/CLAIMS.md says what each was measured on.")
    return 1 if bad else 0


TAG = re.compile(r"<!--claim:([a-z0-9-]+)(?:#(\d+))?-->\s*\**([0-9][0-9,./]*[0-9]|[0-9])?")
UNTAGGED_DOCS = ("README.md", "docs/applications/", "docs/white-paper.md")
MEASURE = re.compile(r"(?<![\w.#/:-])(\d[\d,]*(?:\.\d+)?)\s?(ms|s|GB/s|MB/s|MP/s|%|x|times|slices per second|"
                     r"pages per second|slices/s|pages/s)(?![\w/])|(?<![\w.#/:-])(\d+\.\d+)(?![\w.])")
# numbers that are not measurements: specifications, parameters, standard values (with the reason)
NOT_CLAIMS = {
    "5%": "the margin that makes a win a near tie (won-open-close)", "2.5.4": "OpenJPEG's version", "0.12.0": "nvJPEG2000's version", "0.12": "nvJPEG2000's version",
    "3.12": "Python's version", "14.2.0": "CuPy's version", "6.1": "compute capability",
    "0.8": "EJ2K_GPU_BUDGET's default", "80%": "EJ2K_GPU_BUDGET's default", "0.1.0": "the first version", "0.1.1": "a patch version", "0.1.2": "a patch version", "0.1.3": "a patch version", "0.1.4": "this version",
    "15%": "an earlier routing margin (a parameter)", "3.0": "the PCIe generation",
    "4.0": "a licence version (CC BY 4.0)",
    "2 s": "bench.py's rule: a CPU decode over 2 s is timed once",
}


def _blank(m):
    """The match as spaces, its line breaks kept (so reported line numbers stay right)."""
    return re.sub(r"[^\n]", " ", m.group(0))


HEADING = re.compile(r"^#+ \d+(?:\.\d+)*", re.M)        # a numbered heading ("### 2.1 Tier-1"): not a measurement


def untagged(doc, text):
    """Measured numbers (a value with a unit, or a decimal) that no claim tag checks."""
    if not any(doc.replace("\\", "/").startswith(d) or doc.replace("\\", "/") == d for d in UNTAGGED_DOCS):
        return []
    t = re.sub(r"<!--historical:.*?<!--/historical-->", _blank, text, flags=re.S)
    t = re.sub(r"```.*?```", _blank, t, flags=re.S)
    t = re.sub(r"<!-- ([a-z0-9]+)-table:start -->.*?<!-- \1-table:end -->", _blank,
               t, flags=re.S)                  # generated tables, checked whole (readme_tables.py, wg04_table.py)
    t = re.sub(r"`[^`]*`|\]\([^)]*\)|!\[[^]]*\]", _blank, t)
    t = re.sub(r"\b[Ss]ections? \d+(?:\.\d+)*(?:(?:,| and| to) \d+(?:\.\d+)*)*", _blank, t)
    t = HEADING.sub(_blank, t)
    out = []
    for m in MEASURE.finditer(t):
        num = m.group(1) or m.group(3)
        before = t[max(0, m.start() - 100):m.start()]
        if re.search(r"<!--claim:[a-z0-9-]+(?:#\d+)?-->\s*\**$", before):
            continue
        if num in NOT_CLAIMS or m.group(0).strip() in NOT_CLAIMS:
            continue
        line = t.count("\n", 0, m.start()) + 1
        out.append(f"{doc}:{line}: untagged measured number {m.group(0).strip()!r} (tag it, mark the block "
                   f"historical, or list it in NOT_CLAIMS)")
    return out


def fix_tags():
    """Give each untargeted tag of a multi-element claim the #n of the one element its number equals."""
    computed = {k: fmt(f()) for k, f in CLAIMS.items()}
    changed = 0
    for doc in DOCS():
        p = os.path.join(ROOT, doc)
        text = open(p, encoding="utf-8").read()

        def sub(m):
            nonlocal changed
            k, el, num = m.group(1), m.group(2), m.group(3)
            if el or num is None or k not in computed:
                return m.group(0)
            parts = [x.strip().replace(",", "") for x in computed[k].split(" / ")]
            hits = [i for i, x in enumerate(parts) if x == num.replace(",", "")]
            if len(parts) < 2 or len(hits) != 1:
                return m.group(0)
            changed += 1
            return m.group(0).replace(f"<!--claim:{k}-->", f"<!--claim:{k}#{hits[0] + 1}-->", 1)
        new = TAG.sub(sub, text)
        if new != text:
            open(p, "w", encoding="utf-8", newline="").write(new)
    print(f"{changed} tags given their element")


def main():
    if "--fix-tags" in sys.argv:
        return fix_tags()
    if "--results" in sys.argv:
        use_results(sys.argv[sys.argv.index("--results") + 1])
    if "--compare" in sys.argv:
        return compare()
    computed = {k: fmt(f()) for k, f in CLAIMS.items()}
    if "--write" in sys.argv:
        p = os.path.join(ROOT, "docs", "CLAIMS.md")
        text = open(p, encoding="utf-8").read()
        for k, v in computed.items():
            text = re.sub(rf"^(\| `?{re.escape(k)}`? \| )[^|]+?( \|)", lambda m: m.group(1) + v + m.group(2), text,
                          flags=re.M)
        open(p, "w", encoding="utf-8", newline="").write(text)
    if "--print" in sys.argv:
        for k, v in computed.items():
            print(f"{k}: {v}")
        return 0
    bad = []
    text = open(os.path.join(ROOT, "docs", "CLAIMS.md"), encoding="utf-8").read()
    rows = dict(re.findall(r"^\| `?([a-z0-9-]+)`? \| ([^|]+?) \|", text, re.M))
    rows.pop("id", None)                                    # the table header
    for k, v in computed.items():
        if k not in rows:
            bad.append(f"CLAIMS.md has no row for {k} (computed {v})")
        elif rows[k].strip() != v:
            bad.append(f"CLAIMS.md {k}: '{rows[k].strip()}' but the result gives '{v}'")
    for k in rows:
        if k not in computed:
            bad.append(f"CLAIMS.md row {k} has no computation in doc_numbers.py")
    tagged = 0
    for doc in [d for d in DOCS() if not d.endswith("CLAIMS.md")]:
        p = os.path.join(ROOT, doc)
        if not os.path.exists(p):
            continue
        text = open(p, encoding="utf-8").read()
        for m in TAG.finditer(text):
            k, el, num = m.group(1), m.group(2), m.group(3)
            tagged += 1
            if k not in computed:
                bad.append(f"{doc}: tag {k} is not a claim")
                continue
            if num is None:
                bad.append(f"{doc}: tag {k} is not followed by a number")
                continue
            parts = [x.strip().replace(",", "") for x in computed[k].split(" / ")]
            n = num.replace(",", "")
            if el is None and len(parts) > 1:
                bad.append(f"{doc}: tag {k} needs #n, the element it checks ({computed[k]}); --fix-tags sets it")
            elif el is not None and not 1 <= int(el) <= len(parts):
                bad.append(f"{doc}: tag {k}#{el}: the claim has {len(parts)} elements ({computed[k]})")
            elif parts[int(el) - 1 if el else 0] != n:
                bad.append(f"{doc}: {k}{'#' + el if el else ''} says {num}, the result gives {computed[k]}")
        bad += untagged(doc, text)
    import glob
    for doc in DOCS():
        p = os.path.join(ROOT, doc)
        if not os.path.exists(p):
            continue
        for ref in set(re.findall(r"bench/results/[A-Za-z0-9_./*-]*[A-Za-z0-9_*/]", open(p, encoding="utf-8").read())):
            if not glob.glob(os.path.join(ROOT, ref.rstrip("/"))):
                bad.append(f"{doc}: links {ref}, which is not in the tree")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import wg04_table
    want = wg04_table.table(CURRENT)
    for doc in DOCS():
        text = open(os.path.join(ROOT, doc), encoding="utf-8").read()
        m = re.search(re.escape(wg04_table.START) + r".*?" + re.escape(wg04_table.END), text, re.S)
        if m and m.group(0) != want:
            bad.append(f"{doc}: the WG04 table is not {CURRENT}'s (python tools/wg04_table.py {CURRENT} {doc})")
    import readme_tables
    for doc in DOCS():
        bad += readme_tables.apply(CURRENT, os.path.join(ROOT, doc), check=True)[1]
    bad += charts_check()
    for b in bad:
        print("MISMATCH", b)
    print(f"{len(computed)} claims checked against their results; {tagged} tagged numbers in the docs; "
          f"{len(bad)} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
