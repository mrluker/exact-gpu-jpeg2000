"""Reproduce every published result with one command: fetch and check the data, make the derived files, run the
identity gates in every mode, the fuzzing and every benchmark, and compare each claim with the published value.

python bench/reproduce.py --lib <libopenjp2 2.5.4> [--opj <opj_compress 2.5.4>] [--out <folder>] [--sets all|open]
                          [--stages fetch,survey,gate,fuzz,concurrency,bench,satellite,cards,medical,heritage,memory,
                                    profile,fmad,charts,claims]
                          [--gate-modes all|quick|<mode,...>] [--fuzz-cases N] [--reuse DIR ...] [--no-nvjpeg2000]
                          [--allow-lossy-differences]
python bench/reproduce.py --source-id [<commit>]      (print the source id of the working tree, or of a commit)

Stages (all by default, in this order; each logs to <out>/logs/<step>.log; the run stops at a failed fetch, and goes
on past any other failed step, listing them at the end):
  fetch      bench/fetch_datasets.py: download from the original sources, check SHA-256, unpack, make the photo sets
             and medical series with opj_compress, check every file against bench/datasets.json. A lossy file whose
             encode differs from the list (another compiler's float rounding) stops the run unless
             --allow-lossy-differences: then it is a warning, the files are named in datasets_check.json, and the
             run goes on (the gates and benchmarks then use this machine's encodes)
  survey     bench/ref_survey.py: OpenJPEG's own decode of every corpus file (the reference hashes)
  gate       bench/gate.py in every mode (GATE_MODES: Tier-2 on the CPU and the GPU, each Tier-1 kernel forced, both
             9/7 column kernels, batches, results copied to host, planning as a 2 GB card, ...), then the modes
             compared file by file (bench/compare_tier2.py: the same result in each pair); gates_round.json
  fuzz       bench/fuzz.py: mutated files in eight modes must give OpenJPEG's samples or a decline; --fuzz-cases per
             mode (1,000 by default; the published rounds use 10,000, 80,000 in all). The seed files are made with
             opj_compress if missing (bench/make_generated.py --seeds-only)
  concurrency  bench/concurrency_gate.py: 4 host threads decoding different files at once (decode(), the GPU route,
             the queued Tier-1 kernel forced, decode_batch), with the background measurement running, all checked;
             then again with each thread on its own CUDA stream while another thread keeps dropping the cached GPU
             tables (concurrency_streams.json)
  bench      bench/bench.py (one image at a time, every decoder), bench/batch_bench.py (64 images per call) and
             bench/nvj_paths.py on five photos (nvJPEG2000's decode paths on single-tile files)
  satellite  bench/tile_batch.py on five Sentinel-2 product folders (two L1C products, the L2A product at 10, 20 and
             60 m); bench/nvj_check.py and bench/nvj_paths.py (every nvJPEG2000 decode path) on seven large bands
  cards      the L1C T31TCJ product, the L2A 20 m folder and the book planned as a 2 GB and a 4 GB card
             (EJ2K_GPU_MEMORY_MB: the library budgets as if the card were that size; run on any larger card)
  medical    bench/batch_bench.py and bench/nvj_series.py on the three DICOM series
  heritage   bench/heritage_maps.py on the 48 maps, bench/tile_batch.py on the book, bench/nvj_markers.py
  memory     bench/mem_peak.py: the GPU memory decodes really use against the library's estimate (memory.json)
  profile    bench/stage_profile.py (where one decode's time goes) and, when EJ2K_CUPTI names NVIDIA's CUPTI library,
             bench/cupti_trace.py (this library's kernels)
  fmad       bench/fmad_cost.py: the shipped 9/7 against two throwaway builds that allow fused multiply-adds
  charts     bench/charts.py into <out>/charts (with values.json: every chart's values and its PNG's SHA-256)
  claims     tools/doc_numbers.py --results <out>: every claim of docs/CLAIMS.md computed from this run, beside the
             published value (another machine gives other times; counts of identical files must be equal)

nvJPEG2000 (NVIDIA's decoder, for the comparisons) is used when bench/nvjpeg2k.py can load it (NVJPEG2K_DLL, or
the nvidia-nvjpeg2k package); without it those columns are left out. The result files keep this machine's paths
until tools/sanitize_results.py is run on them. The data root and downloads folder are $EJ2K_DATA and
$EJ2K_DOWNLOADS (default: data/ and downloads/ next to bench/). See docs/DATASETS.md.

Not made by this command, as both need an older source: concurrency_old_code.json in release 19 (the concurrency
gate on the code before its fix: bench/concurrency_gate.py --src <that code's src folder>) and r1_old_vs_new.json in
release 20 (tests/test_audit_regressions.py's test_dropped_tables_are_not_reused_under_a_queued_kernel, called three
times with the src folder of commit 14d9cd2 (private development history, not in the public repository) first on
sys.path, then three times with this one's).
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STAGES = ["fetch", "survey", "gate", "fuzz", "concurrency", "bench", "satellite", "cards", "medical", "heritage",
          "memory", "profile", "fmad", "charts", "claims"]
BENCH_SETS = "sizes,sizes-lossy,bpp-lossy,bpp-lossless,ladder-L-rgb8,ladder-Y-rgb8,ladder-L-gray16,satellite"
PRODUCTS = {   # result tag -> the folders of the product's files (the T33UWP L1C bands came in two downloads)
    "sentinel2-T31TCJ-20240713-L1C": ["sentinel2-T31TCJ-20240713-L1C"],
    "sentinel2-T33UWP-20230711-L1C": ["sentinel2-T33UWP-20230711", "sentinel2-T33UWP-20230711-L1C-rest"],
    "sentinel2-T33UWP-20230711-L2A_R10m": ["sentinel2-T33UWP-20230711-L2A/R10m"],
    "sentinel2-T33UWP-20230711-L2A_R20m": ["sentinel2-T33UWP-20230711-L2A/R20m"],
    "sentinel2-T33UWP-20230711-L2A_R60m": ["sentinel2-T33UWP-20230711-L2A/R60m"],
}
CARD_PRODUCTS = ["sentinel2-T31TCJ-20240713-L1C", "sentinel2-T33UWP-20230711-L2A_R20m"]
CONCURRENCY_FILES = ["sizes/Y-rgb8/4MP.j2k", "sizes/Y-rgb8/2MP.j2k", "sizes/Y-rgb8/1MP.j2k", "sizes/L-rgb8/1MP.j2k",
                     "sizes/L-rgb8/4MP.j2k", "sizes/Y-rgb8/0.25MP.j2k", "bpp/Y-rgb8/r12.j2k", "bpp/Y-rgb8/r4.j2k",
                     "batchset/Y-rgb8/4MP/00.j2k", "batchset/Y-rgb8/4MP/01.j2k", "batchset/L-rgb8/1MP/00.j2k",
                     "matrix/L-tiles512/deer.j2k", "matrix/Y-tiles-prec/deer.j2k", "matrix/Y9-default/spider_web.j2k",
                     "sizes/Y-rgb8/8MP.j2k"]
PHOTOS_NVJ = ["ladder/ladder-L-rgb8/big_building.j2k", "ladder/ladder-Y-rgb8/big_building.j2k", "sizes/L-rgb8/16MP.j2k",
              "sizes/Y-rgb8/4MP.j2k", "sizes/L-rgb8/1MP.j2k"]
SERIES = ["ct-lidc0001/L", "ct-lidc0001/Y", "mr-upenn-t2/L", "mr-upenn-t2/Y", "mr-upenn-perf/L", "mr-upenn-perf/Y"]
NVJ_PATH_THREADS = "2,4,8,16,24,32"
NVJ_TILE_THREADS = "16,24,32"
# gate modes: name -> (extra environment, extra bench/gate.py arguments)
GATE_MODES = {
    "native": ({}, []),
    "native2": ({}, []),                                            # the same again: a run is repeatable
    "gput2": ({"EJ2K_TIER2": "gpu"}, []),
    "t2serial": ({"EJ2K_T2_THREADS": "1"}, []),
    "batch": ({}, ["--batch", "16"]),
    "batchall": ({"EJ2K_BATCH_ALONE_CB": "0"}, ["--batch", "16"]),  # every file merged into the batches
    "batchhost": ({}, ["--batch", "16", "--to-host"]),
    "tohost": ({}, ["--to-host"]),
    "cap2g": ({"EJ2K_GPU_MEMORY_MB": "2048"}, []),
    "cap2g_batch": ({"EJ2K_GPU_MEMORY_MB": "2048"}, ["--batch", "16"]),
    "cap2g_batchhost": ({"EJ2K_GPU_MEMORY_MB": "2048"}, ["--batch", "16", "--to-host"]),
    "t1shared": ({}, ["--t1", "shared"]),
    "t1shared_opj": ({}, ["--t1", "shared_opj"]),
    "t1wpb": ({}, ["--t1", "wpb"]),
    "t1wpb8": ({}, ["--t1", "wpb8"]),
    "t1global": ({}, ["--t1", "global"]),
    "dwtlines": ({"EJ2K_DWT97_COLS": "lines"}, []),
    "dwtcopy": ({"EJ2K_DWT97_COLS": "copy"}, []),
    "head64": ({"EJ2K_T1_SPLIT_TAIL": "0", "EJ2K_T1_SPLIT_HEAD": "64"}, []),
}
# pairs of modes that must give the same result on every file (the 2 GB card modes decline more: compared together)
GATE_PAIRS = [("native", m) for m in ("native2", "gput2", "t2serial", "batch", "batchall", "batchhost", "tohost",
                                      "dwtlines", "dwtcopy", "head64")] + [
    ("cap2g_batch", "cap2g_batchhost"), ("t1shared", "t1wpb"), ("t1shared", "t1shared_opj"), ("t1wpb", "t1global"),
    ("t1wpb", "t1wpb8")]
# fuzz modes: name -> (seed, extra environment, extra bench/fuzz.py arguments)
FUZZ_MODES = {
    "native": (281, {}, []),
    "gput2": (282, {"EJ2K_TIER2": "gpu"}, []),
    "t1wpb": (283, {}, ["--t1", "wpb"]),
    "t1global": (284, {}, ["--t1", "global"]),
    "batch": (285, {}, ["--batch"]),
    "t1wpb8": (286, {}, ["--t1", "wpb8"]),
    "t1shared": (287, {}, ["--t1", "shared"]),
    "head64": (288, {"EJ2K_T1_SPLIT_TAIL": "0", "EJ2K_T1_SPLIT_HEAD": "64"}, []),
}
FMAD_ORDER = ["exact", "fmad", "fmad_ops", "fmad_ops", "fmad", "exact"] * 2
FMAD_FILES = ["ladder/ladder-Y-rgb8/big_building.j2k", "sizes/Y-rgb8/16MP.j2k", "sizes/Y-rgb8/4MP.j2k",
              "sizes/Y-rgb8/1MP.j2k"]
PROFILE_FILES = ["ladder/ladder-Y-rgb8/big_building.j2k", "sizes/Y-rgb8/4MP.j2k", "sizes/L-rgb8/1MP.j2k",
                 "sizes/L-rgb8/0.25MP.j2k", "sizes/Y-rgb8/1MP.j2k", "ladder/ladder-L-rgb8/big_building.j2k"]


class Run:
    def __init__(self, a):
        self.a, self.out = a, a.out
        self.logs = os.path.join(a.out, "logs")
        os.makedirs(self.logs, exist_ok=True)
        self.env = dict(os.environ, EJ2K_DATA=a.data, EJ2K_DOWNLOADS=a.downloads, EJ2K_OPENJPEG=a.lib)
        self.failed = []

    def py(self, name, args, script=None, env=None):
        """Run one step: python -u <script> <args>, output to logs/<name>.log."""
        cmd = [sys.executable, "-u", script or os.path.join(HERE, name.split(":")[0] + ".py")] + args
        t0 = time.time()
        with open(os.path.join(self.logs, name.replace(":", "_") + ".log"), "w", encoding="utf-8") as log:
            rc = subprocess.run(cmd, cwd=REPO, env=dict(self.env, **(env or {})), stdout=log,
                                stderr=subprocess.STDOUT).returncode
        print(f"  {name}: rc {rc}, {time.time() - t0:,.0f} s", flush=True)
        if rc:
            self.failed.append(name)
        return rc == 0

    def o(self, *parts):
        return os.path.join(self.out, *parts)

    def d(self, *parts):
        return os.path.join(self.a.data, *parts)

    def dl(self, *parts):
        return os.path.join(self.a.downloads, *parts)

    def g(self, rel):
        return self.d("generated", *rel.split("/"))


def git(*args):
    return subprocess.run(["git", "-c", f"safe.directory={REPO}", "-C", REPO] + list(args), capture_output=True,
                          text=True)


def in_git():
    """True when this folder is a git checkout of its own and git runs (a downloaded archive is not)."""
    try:
        r = git("rev-parse", "--show-toplevel")
    except OSError:
        return False
    return r.returncode == 0 and os.path.normcase(os.path.abspath(r.stdout.strip())) == os.path.normcase(REPO)


# files git would not store (.gitignore), left out when the source id is taken from the files on disk
NOT_SOURCE = (".pyc", ".dll", ".so", ".dylib", ".obj", ".lib", ".exp", ".log")


def blob_id(path):
    """git's blob id of a file: SHA-1 over "blob <size>", a zero byte and the content (what git hash-object gives)."""
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def source_id(commit=None):
    """An id of the library's source that survives a squashed history: SHA-256 over the sorted lines "<path> <git blob
    id>" of every file under src/ and native/ (git's blob id is a hash of the content alone). commit=None: the working
    tree (tracked and untracked files, as git would store them; outside a git checkout, the files on disk less those
    .gitignore leaves out); else that commit's files. Returns the id and the number of files."""
    lines = source_lines(commit)
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest(), len(lines)


def source_lines(commit=None):
    """The sorted "<path> <git blob id>" lines the source id is the SHA-256 of (run.json keeps them, so two runs'
    sources can be compared file by file)."""
    if not in_git():
        if commit:
            raise SystemExit("not a git checkout: only the source id of the files on disk can be computed")
        lines = []
        for top in ("src", "native"):
            for d, dirs, names in os.walk(os.path.join(REPO, top)):
                dirs[:] = [x for x in dirs if x != "__pycache__" and not x.endswith(".egg-info")]
                for nm in names:
                    if not nm.endswith(NOT_SOURCE):
                        p = os.path.join(d, nm)
                        lines.append(f"{os.path.relpath(p, REPO).replace(os.sep, '/')} {blob_id(p)}")
        lines.sort()
    elif commit:
        out = git("ls-tree", "-r", commit, "--", "src", "native").stdout
        lines = sorted(f"{ln.split(chr(9))[1]} {ln.split()[2]}" for ln in out.splitlines() if ln.strip())
    else:
        files = git("ls-files", "--cached", "--others", "--exclude-standard", "--", "src", "native").stdout.split()
        files = [f for f in sorted(set(files)) if os.path.isfile(os.path.join(REPO, f))]
        ids = git("hash-object", "--", *files).stdout.split() if files else []
        lines = sorted(f"{f} {i}" for f, i in zip(files, ids))
    return lines


def run_record(lib):
    """What produced this folder: the commit and the source id, the library, the GPU and its driver, the OS and the
    tools."""
    import platform
    rec = dict(os=platform.platform(), python=sys.version.split()[0], cpu=platform.processor(),
               cpu_threads=os.cpu_count())
    if in_git():
        rec["commit"] = git("rev-parse", "HEAD").stdout.strip()
        rec["uncommitted_changes"] = bool(git("status", "--porcelain", "--untracked-files=no").stdout.strip())
        sid, n = source_id()
        rec.update(source_id=sid, source_files=n, source_id_equals_commit=sid == source_id(rec["commit"])[0])
    else:                                      # e.g. a downloaded archive: the id of the files on disk
        sid, n = source_id()
        rec.update(commit="no git", uncommitted_changes=None, source_id=sid, source_files=n,
                   source_id_equals_commit=None)
    rec["source_lines"] = source_lines()
    code = ("import json, sys, numpy, cupy; sys.path.insert(0, %r); import exact_gpu_jpeg2000 as e; "
            "from exact_gpu_jpeg2000 import _openjpeg; rt = cupy.cuda.runtime; p = rt.getDeviceProperties(0); "
            "print(json.dumps(dict(library=e.__version__, numpy=numpy.__version__, cupy=cupy.__version__, "
            "gpu=p['name'].decode(), gpu_memory_mb=p['totalGlobalMem'] >> 20, cuda_driver=rt.driverGetVersion(), "
            "cuda_runtime=rt.runtimeGetVersion(), openjpeg=_openjpeg.version())))") % os.path.join(REPO, "src")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=dict(os.environ, EJ2K_OPENJPEG=lib))
    try:
        rec.update(json.loads(p.stdout.strip().splitlines()[-1]))
    except (ValueError, IndexError):
        rec["versions_error"] = (p.stderr or "")[-300:]
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        rec["nvidia_driver"] = smi.splitlines()[0] if smi else None
    except OSError:
        rec["nvidia_driver"] = None
    return rec


def nvj_available(env):
    code = "import sys; sys.path.insert(0, r'%s'); import nvjpeg2k; nvjpeg2k.NvJpeg2k()" % HERE
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True).returncode == 0


def gate_summary(r, modes):
    """gates_round.json: per mode the counts by status; the mode pairs compared; the native mode file by file with
    each file's dataset (bench/datasets.json)."""
    man = {e["path"]: e for e in json.load(open(os.path.join(HERE, "datasets.json")))["files"]}
    out = dict(round=os.path.basename(r.out), modes={}, compared={})
    for m in modes:
        p = r.o(f"gate_{m}.json")
        if not os.path.isfile(p):
            continue
        g = json.load(open(p))
        c = collections.Counter(f["status"] for f in g["files"])
        out["modes"][m] = dict(files=len(g["files"]), by_status=dict(c), regressions=len(g.get("regressions", [])),
                               t1_route=g["conditions"].get("t1_route"), to_host=g["conditions"].get("to_host", False),
                               env=GATE_MODES[m][0], args=GATE_MODES[m][1])
        out.setdefault("openjpeg", g["conditions"].get("openjpeg"))
        print(f"  {m}: {len(g['files'])} files, {dict(c)}")
    for x, y in GATE_PAIRS:
        if x in out["modes"] and y in out["modes"]:
            p = subprocess.run([sys.executable, os.path.join(HERE, "compare_tier2.py"), r.o(f"gate_{x}.json"),
                                r.o(f"gate_{y}.json")], capture_output=True, text=True)
            out["compared"][f"{x} / {y}"] = dict(same_result=p.returncode == 0,
                                                 summary=(p.stdout.strip().splitlines() or [""])[-1])
            if p.returncode:
                r.failed.append(f"gate compare {x} / {y}")
            print(f"  {x} / {y}: {out['compared'][f'{x} / {y}']['summary']}")
    if os.path.isfile(r.o("gate_native.json")):
        tiers = collections.defaultdict(collections.Counter)
        files = []
        for f in json.load(open(r.o("gate_native.json")))["files"]:
            e = man.get(f["file"], {})
            files.append(dict(file=f["file"], dataset=e.get("dataset", "?"), headline=e.get("headline", False),
                              status=f["status"], reason=f.get("reason", "")[:160]))
            tiers[e.get("dataset", "?")][f["status"]] += 1
        out["native_by_dataset"] = {k: dict(v) for k, v in tiers.items()}
        out["native_files"] = files
    if os.path.isfile(r.o("fuzz.json")):
        out["fuzz"] = json.load(open(r.o("fuzz.json")))
    json.dump(out, open(r.o("gates_round.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lib", default=os.environ.get("EJ2K_OPENJPEG", ""), help="libopenjp2 2.5.4 (the reference)")
    ap.add_argument("--opj", default=os.environ.get("EJ2K_OPJ_COMPRESS", ""),
                    help="opj_compress 2.5.4 (default: next to --lib)")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "reproduce_" + time.strftime("%Y%m%d")))
    ap.add_argument("--sets", default="all", choices=["all", "open"],
                    help="open: only the openly licensed sets (no WG04, conformance or non-regression files)")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--gate-modes", default="all",
                    help="all (every mode of GATE_MODES), quick (native and batch) or a comma-separated list")
    ap.add_argument("--fuzz-cases", type=int, default=1000, help="cases per fuzz mode (published rounds: 10000)")
    ap.add_argument("--data", default=os.environ.get("EJ2K_DATA") or os.path.join(REPO, "data"))
    ap.add_argument("--downloads", default=os.environ.get("EJ2K_DOWNLOADS") or os.path.join(REPO, "downloads"))
    ap.add_argument("--reuse", action="append", default=[], help="passed to fetch_datasets.py")
    ap.add_argument("--no-nvjpeg2000", action="store_true")
    ap.add_argument("--allow-lossy-differences", action="store_true",
                    help="a lossy file whose encode differs from the list is a warning, not a failure")
    ap.add_argument("--source-id", nargs="?", const="", default=None, metavar="COMMIT",
                    help="print the source id (of the working tree, or of COMMIT) and stop")
    a = ap.parse_args()
    if a.source_id is not None:
        sid, n = source_id(a.source_id or None)
        print(json.dumps(dict(source_id=sid, source_files=n, of=a.source_id or "working tree")))
        return 0
    if not a.lib or not os.path.isfile(a.lib):
        raise SystemExit("--lib: the libopenjp2 2.5.4 library (docs/getting-started.md says how to build it)")
    if not a.opj:
        exe = "opj_compress.exe" if os.name == "nt" else "opj_compress"
        a.opj = os.path.join(os.path.dirname(a.lib), exe)
    a.out = os.path.abspath(a.out)
    stages = [s for s in a.stages.split(",") if s]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stages: {unknown}; known: {STAGES}")
    modes = (list(GATE_MODES) if a.gate_modes == "all" else ["native", "batch"] if a.gate_modes == "quick"
             else [m for m in a.gate_modes.split(",") if m])
    unknown = [m for m in modes if m not in GATE_MODES]
    if unknown:
        raise SystemExit(f"unknown gate modes: {unknown}; known: all, quick, {', '.join(GATE_MODES)}")
    r = Run(a)
    nvj = not a.no_nvjpeg2000 and nvj_available(r.env)
    print(f"output {a.out}; data {a.data}; downloads {a.downloads}; nvJPEG2000 {'yes' if nvj else 'not used'}")
    json.dump(dict(started=time.strftime("%Y-%m-%d %H:%M"), sets=a.sets, stages=stages, gate_modes=modes,
                   fuzz_cases_per_mode=a.fuzz_cases if "fuzz" in stages else 0, nvjpeg2000=nvj,
                   **run_record(a.lib)), open(r.o("run.json"), "w"), indent=1)
    gate_sets = [] if a.sets == "all" else ["--sets", "generated,satellite"]

    if "fetch" in stages:
        print("fetch")
        args = ["--sets", a.sets, "--data", a.data, "--downloads", a.downloads, "--opj", a.opj,
                "--report", r.o("datasets_check.json")]
        for x in a.reuse:
            args += ["--reuse", x]
        if a.allow_lossy_differences:
            args.append("--allow-lossy-differences")
        if not r.py("fetch_datasets", args):
            raise SystemExit("fetch failed: see " + os.path.join(r.logs, "fetch_datasets.log"))
    if "survey" in stages:
        print("survey")
        r.py("ref_survey", ["--lib", a.lib, "--out", r.o("survey.json")] + gate_sets)
    if "gate" in stages:
        print("gate")
        for m in modes:
            env, extra = GATE_MODES[m]
            r.py(f"gate:{m}", ["--ref", r.o("survey.json"), "--out", r.o(f"gate_{m}.json")] + gate_sets + extra,
                 env=env)
        gate_summary(r, modes)
    if "fuzz" in stages:
        print("fuzz")
        seeds = r.d("fuzzseeds", "seeds")
        if not os.path.isdir(seeds):
            r.py("make_generated:seeds", ["--opj", a.opj, "--rgb8", r.d("rgb8bit"), "--gray16", r.d("gray16bit"),
                                          "--out", r.d("fuzzseeds"), "--seeds-only"])
        runs = []
        for m, (seed, env, extra) in FUZZ_MODES.items():
            p = r.o("fuzz", f"fuzz_{m}.json")
            os.makedirs(r.o("fuzz"), exist_ok=True)
            r.py(f"fuzz:{m}", ["--seeds", seeds, "--cases", str(a.fuzz_cases), "--seed", str(seed), "--workers", "2",
                               "--out", p] + extra, env=env)
            if os.path.isfile(p):
                fz = json.load(open(p))
                runs.append(dict(run=m, cases=fz["cases"], seed=fz["seed"], t1_route=fz.get("t1_route"),
                                 batch=fz.get("batch", False), env=env, seed_files=len(fz.get("seeds", [])),
                                 counts=fz.get("counts"), findings=len(fz.get("findings", []))))
        json.dump(dict(runs=runs, cases=sum(x["cases"] for x in runs), findings=sum(x["findings"] for x in runs)),
                  open(r.o("fuzz.json"), "w"), indent=1)
        if "gate" in stages:
            gate_summary(r, modes)                # (gates_round.json carries the fuzzing too)
    if "concurrency" in stages:
        print("concurrency")
        files = [f for f in (r.g(p) for p in CONCURRENCY_FILES) if os.path.isfile(f)]
        r.py("concurrency_gate", ["--out", r.o("concurrency.json"), "--threads", "4", "--rounds", "3", "--measure"]
             + files)
        r.py("concurrency_gate:streams", ["--out", r.o("concurrency_streams.json"), "--threads", "4", "--rounds", "3",
                                          "--streams", "--drop-tables"] + files)
    if "bench" in stages:
        print("bench")
        sets = BENCH_SETS + (",medical,medical-lossy" if a.sets == "all" else "")
        r.py("bench", ["--out", r.o("bench.json"), "--sets", sets])
        b = r.d("generated", "batchset")
        dirs = ",".join(os.path.join(b, k, s) for k in ("L-rgb8", "Y-rgb8") for s in ("0.0625MP", "0.25MP", "1MP", "4MP"))
        r.py("batch_bench:ours", ["--out", r.o("batch.json"), "--batch", "64", "--decoders", "ours", "--dirs", dirs])
        if nvj:
            r.py("batch_bench:nvj", ["--out", r.o("batch_nvj.json"), "--batch", "64", "--decoders", "nvjpeg2000",
                                     "--dirs", dirs])
            r.py("nvj_paths:photos", ["--out", r.o("nvj_paths_photos.json"), "--threads", "2,4,8"]
                 + [r.g(p) for p in PHOTOS_NVJ])
    if "satellite" in stages:
        print("satellite")
        for tag, folders in PRODUCTS.items():
            d = [x for f in folders for x in ("--dir", r.dl(*f.split("/")))]
            r.py(f"tile_batch:ours_{tag}", ["--out", r.o(f"sat_batch_ours_{tag}.json")] + d)
            r.py(f"tile_batch:tohost_{tag}", ["--skip-openjpeg", "--to-host", "--out",
                                              r.o(f"sat_batch_ours_tohost_{tag}.json")] + d)
            if nvj:
                r.py(f"tile_batch:nvj_{tag}", ["--out", r.o(f"sat_batch_nvj_{tag}.json"), "--decoders",
                                               "nvjpeg2000", "--nvj-tile-threads", NVJ_TILE_THREADS] + d)
        s2 = r.d("sentinel2")
        files = [os.path.join(s2, f"T33UWP_20230711T094549_{b}.jp2") for b in ("B02", "B08", "TCI")] + [
            r.dl("sentinel2-T31TCJ-20240713-L1C", "T31TCJ_20240713T104619_B02.jp2"),
            r.dl("sentinel2-T33UWP-20230711-L2A", "R10m", "T33UWP_20230711T094549_B02_10m.jp2")] + [
            os.path.join(s2, f"T33UWP_20230711T094549_{b}.jp2") for b in ("B05", "B01")]
        r.py("nvj_check:ours", ["--out", r.o("ours_check.json"), "--ours"] + files)
        if nvj:
            r.py("nvj_check:nvj", ["--out", r.o("nvj_check.json")] + files)
            r.py("nvj_paths", ["--out", r.o("nvj_paths.json"), "--threads", NVJ_PATH_THREADS] + files)
    book = r.d("heritage", "ia-specimensofborde00ameriala")
    if "cards" in stages:
        print("cards")
        os.makedirs(r.o("cards"), exist_ok=True)
        for cap in (2048, 4096):
            env = {"EJ2K_GPU_MEMORY_MB": str(cap)}
            for tag in CARD_PRODUCTS:
                d = [x for f in PRODUCTS[tag] for x in ("--dir", r.dl(*f.split("/")))]
                r.py(f"tile_batch:cap{cap}_{tag}", ["--skip-openjpeg", "--out",
                                                    r.o("cards", f"cap{cap}_{tag}.json")] + d, env=env)
                r.py(f"tile_batch:cap{cap}_tohost_{tag}", ["--skip-openjpeg", "--to-host", "--out",
                                                           r.o("cards", f"cap{cap}_tohost_{tag}.json")] + d, env=env)
            r.py(f"tile_batch:cap{cap}_book", ["--skip-openjpeg", "--chunk", "16", "--out",
                                               r.o("cards", f"cap{cap}_book.json"), "--dir", book], env=env)
    if "medical" in stages:
        print("medical")
        dirs = ",".join(r.d("medical-series", *s.split("/")) for s in SERIES)
        r.py("batch_bench:series_ours", ["--out", r.o("series_ours.json"), "--batch", "1000", "--decoders", "ours",
                                         "--dirs", dirs])
        r.py("nvj_series:ours", ["--out", r.o("ours_series.json"), "--dirs", dirs, "--ours"])
        if nvj:
            r.py("batch_bench:series_nvj", ["--out", r.o("series_nvj.json"), "--batch", "1000", "--decoders",
                                            "nvjpeg2000", "--dirs", dirs])
            r.py("nvj_series:nvj", ["--out", r.o("nvj_series.json"), "--dirs", dirs])
    if "heritage" in stages:
        print("heritage")
        maps = sorted(glob.glob(r.dl("loc-maps-of-cities", "*.jp2")))
        r.py("heritage_maps:ours", ["--out", r.o("maps_ours.json")] + maps)
        r.py("tile_batch:book_ours", ["--out", r.o("book_ours.json"), "--dir", book, "--chunk", "16"])
        if nvj:
            r.py("heritage_maps:nvj", ["--nvj", "--out", r.o("maps_nvj.json")] + maps)
            r.py("tile_batch:book_nvj", ["--out", r.o("book_nvj.json"), "--dir", book, "--decoders", "nvjpeg2000",
                                         "--nvj-tile-threads", NVJ_TILE_THREADS])
            m = r.d("generated", "matrix")
            marked = sorted(p for s in ("L-sop-eph", "Y9-sop-eph", "L-default", "Y9-default", "L-plt-tlm", "Y9-plt-tlm")
                            for p in glob.glob(os.path.join(m, s, "*.j2k")))
            r.py("nvj_markers:open", ["--out", r.o("nvj_markers_open.json")] + marked)
            r.py("nvj_markers:loc", ["--out", r.o("nvj_markers_loc.json")] + maps)
    if "memory" in stages:
        print("memory")
        g, s2, ms = r.d("generated"), r.d("sentinel2"), r.d("medical-series")
        files = [r.g(p) for p in ("sizes/L-rgb8/0.0625MP.j2k", "sizes/L-rgb8/1MP.j2k", "sizes/L-rgb8/4MP.j2k",
                                  "sizes/L-rgb8/16MP.j2k", "sizes/Y-rgb8/1MP.j2k", "sizes/Y-rgb8/4MP.j2k",
                                  "sizes/Y-rgb8/16MP.j2k", "ladder/ladder-L-rgb8/big_building.j2k",
                                  "ladder/ladder-Y-rgb8/big_building.j2k", "ladder/ladder-L-gray16/big_building.j2k")]
        files += [os.path.join(s2, f"T33UWP_20230711T094549_{b}.jp2") for b in ("B01", "B05", "B02", "TCI")]
        files += [os.path.join(ms, "ct-lidc0001", "L", "0066.j2k"), os.path.join(ms, "mr-upenn-perf", "L", "0450.j2k"),
                  r.dl("loc-maps-of-cities", "pm001066.jp2"), r.dl("loc-maps-of-cities", "pm009750.jp2"),
                  os.path.join(book, "specimensofborde00ameriala_0100.jp2")]
        batches = [f"book={book}:16", f"ct={os.path.join(ms, 'ct-lidc0001', 'L')}",
                   f"perf={os.path.join(ms, 'mr-upenn-perf', 'L')}",
                   f"s2t31={r.dl('sentinel2-T31TCJ-20240713-L1C')}"]
        os.makedirs(r.o("memory"), exist_ok=True)
        r.py("mem_peak:files", ["--out", r.o("memory", "files.json"), "--files"] + [f for f in files if os.path.isfile(f)])
        r.py("mem_peak:batches", ["--out", r.o("memory", "batches.json"), "--batch"] + batches
             + [f"batch4mp={os.path.join(g, 'batchset', 'L-rgb8', '4MP')}:64"])
        for cap in (2048, 4096):
            r.py(f"mem_peak:cap{cap}", ["--out", r.o("memory", f"cap{cap}.json"), "--batch"] + batches,
                 env={"EJ2K_GPU_MEMORY_MB": str(cap)})
        try:
            ld = lambda n: json.load(open(r.o("memory", n)))           # noqa: E731
            json.dump(dict(about="GPU memory a decode really allocates (CuPy pool peak) against the library's "
                                 "estimate (bench/mem_peak.py). Per file: no cap. Per batch: no cap, then planning as "
                                 "a 2 GB and a 4 GB card (EJ2K_GPU_MEMORY_MB); peak_mb is for the whole call, with "
                                 "every result still held.",
                           files=ld("files.json")["files"], batches_uncapped=ld("batches.json")["batches"],
                           batches_cap_2048_mb=ld("cap2048.json")["batches"],
                           batches_cap_4096_mb=ld("cap4096.json")["batches"]),
                      open(r.o("memory.json"), "w"), indent=1)
        except (OSError, KeyError, ValueError) as e:
            r.failed.append(f"memory summary ({e})")
    if "profile" in stages:
        print("profile")
        files = [r.g(p) for p in PROFILE_FILES]
        r.py("stage_profile", ["ours", r.o("stage_ours.json")] + files)
        if os.environ.get("EJ2K_CUPTI"):
            r.py("cupti_trace", ["ours", r.o("cupti_ours.json")] + files)
        else:
            print("  cupti_trace: skipped (EJ2K_CUPTI not set)")
    if "fmad" in stages:
        print("fmad")
        files = [r.g(p) for p in FMAD_FILES]
        os.makedirs(r.o("fmad"), exist_ok=True)
        runs = []
        for i, v in enumerate(FMAD_ORDER, 1):
            p = r.o("fmad", f"{i:02d}_{v}.json")
            if r.py(f"fmad_cost:{i:02d}_{v}", [v, p] + files) and os.path.isfile(p):
                fs = json.load(open(p))
                runs.append(dict(run=i, variant=v, files=fs if isinstance(fs, list) else fs.get("files", fs)))
        json.dump(dict(what="bench/fmad_cost.py on this run's source: the shipped build (exact) against two "
                            "throwaway builds, --fmad=true alone (fmad: the explicit _rn intrinsics still forbid "
                            "contraction) and --fmad=true with plain operators (fmad_ops: NVRTC may fuse "
                            "multiply-adds), in the order " + ", ".join(FMAD_ORDER) + "; per run, the median of 9 "
                            "decodes after a warm-up.", runs=runs), open(r.o("fmad_cost.json"), "w"), indent=1)
    if "charts" in stages and os.path.isfile(r.o("bench.json")):
        print("charts")
        args = ["--bench", r.o("bench.json"), "--out", r.o("charts"), "--release", a.out, "--medical", a.out]
        if os.path.isfile(r.o("batch.json")):
            args += ["--batch", r.o("batch.json")]
        if os.path.isfile(r.o("batch_nvj.json")):
            args += ["--batch-nvj", r.o("batch_nvj.json")]
        r.py("charts", args)
    if "claims" in stages:
        print("claims")
        r.py("doc_numbers", ["--results", a.out, "--compare"], script=os.path.join(REPO, "tools", "doc_numbers.py"))
        print(open(os.path.join(r.logs, "doc_numbers.log"), encoding="utf-8").read())
    print("failed steps: " + (", ".join(r.failed) if r.failed else "none"))
    return 1 if r.failed else 0


if __name__ == "__main__":
    sys.exit(main())
