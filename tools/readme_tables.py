"""The README's generated tables, from a release's bench.json, written between their markers:

  <!-- main-table:start --> ... <!-- main-table:end -->      photos of 1, 4, 16 and 39 MP, lossless and lossy: this
      library, nvJPEG2000 and OpenJPEG, the result in GPU memory and in host memory, and which are identical
  <!-- losses-table:start --> ... <!-- losses-table:end -->  every benchmark file on which another decoder is faster
      than decode() choosing the route, with the route it took

python tools/readme_tables.py <release folder under bench/results> <file.md> [...]      (rewrite in place)
python tools/readme_tables.py <release folder> --check <file.md> [...]                  (exit 1 if a table differs)
"""
import json
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
G, A, AH = "exact-gpu-jpeg2000", "exact-gpu-jpeg2000, decode()", "exact-gpu-jpeg2000, decode(), to host"
N, NH = "nvJPEG2000", "nvJPEG2000, to host"
O8, O1, PIL = "OpenJPEG, 8 threads", "OpenJPEG, 1 thread", "Pillow"
WG04 = ("medical", "medical-lossy")
MARK = {"main": ("<!-- main-table:start -->", "<!-- main-table:end -->"),
        "losses": ("<!-- losses-table:start -->", "<!-- losses-table:end -->")}


def ms(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def pct(x):
    return f"{100 * x:.1f}%" if x < 0.1 else f"{100 * x:.0f}%"


def load(release):
    return json.load(open(os.path.join(ROOT, "bench", "results", release, "bench.json")))["files"]


def main_table(release):
    fs = {(f["set"], f["file"]): f for f in load(release)}
    rows = [("lossless", "photo crop, 1 MP", ("sizes", "1MP.j2k")), ("lossless", "photo crop, 4 MP", ("sizes", "4MP.j2k")),
            ("lossless", "photo crop, 16 MP", ("sizes", "16MP.j2k")),
            ("lossless", "photo, 39 MP", ("ladder-L-rgb8", "big_building.j2k")),
            ("lossy", "photo crop, 1 MP", ("sizes-lossy", "1MP.j2k")),
            ("lossy", "photo crop, 4 MP", ("sizes-lossy", "4MP.j2k")),
            ("lossy", "photo crop, 16 MP", ("sizes-lossy", "16MP.j2k")),
            ("lossy", "photo, 39 MP", ("ladder-Y-rgb8", "big_building.j2k"))]
    out = [MARK["main"][0], "",
           f"Release `{release}`; ms per image, one at a time, RGB 8-bit, public data; this library as `decode()` "
           f"is called (the route it picks, its own overhead included); fastest of the GPU-memory columns in bold. "
           f"Identical: every sample equals OpenJPEG 2.5.4's.", "",
           "| image | coding | this library | nvJPEG2000 | this library, to host | nvJPEG2000, to host | "
           "OpenJPEG, 8 threads | identical: this library / nvJPEG2000 |",
           "|---|---|---|---|---|---|---|---|"]
    for coding, name, k in rows:
        d = fs[k]["decoders"]
        g, n = d[A]["ms"], d[N]["ms"]
        gs, ns = (f"**{ms(g)}**", ms(n)) if g < n else (ms(g), f"**{ms(n)}**")
        same = lambda v: "yes" if v.get("identical") else "no"          # noqa: E731
        out.append(f"| {name} | {coding} | {gs} | {ns} | {ms(d[AH]['ms'])} | {ms(d[NH]['ms'])} | "
                   f"{ms(d[O8]['ms'])} | {same(d[A])} / {same(d[N])} |")
    out += ["", MARK["main"][1]]
    return "\n".join(out)


def nvj_best(release):
    """File name -> nvJPEG2000's fastest measured path, ms (bench/nvj_paths.py), where the release measured it."""
    p = os.path.join(ROOT, "bench", "results", release, "nvj_paths.json")
    if not os.path.isfile(p):
        return {}
    return {os.path.basename(r["file"]): min(v["ms"] for v in r["paths"].values() if "ms" in v)
            for r in json.load(open(p))["files"] if any("ms" in v for v in r["paths"].values())}


def _with_nvj_best(release, f):
    """f's decoders, nvJPEG2000's time lowered to its fastest measured path where that is lower."""
    d = dict(f["decoders"])
    b = nvj_best(release).get(f["file"])
    if b is not None and "ms" in d.get(N, {}) and b < d[N]["ms"]:
        d[N] = dict(d[N], ms=b, path="fastest of its paths")
    return d


def losses_table(release):
    fs = load(release)
    rows = []
    for f in fs:
        d = _with_nvj_best(release, f)
        a = d[A]["ms"]
        best = min((d[o]["ms"], o) for o in (N, O8, O1, PIL) if "ms" in d.get(o, {}))
        if best[0] < a:
            rows.append((f, a, d[A].get("route", "?"), d[G]["ms"], best))
    rows.sort(key=lambda r: (r[0]["set"] in WG04, r[0]["set"], r[0]["file"]))
    n_open = sum(f["set"] not in WG04 for f in fs)
    l_open = sum(r[0]["set"] not in WG04 for r in rows)
    out = [MARK["losses"][0], "",
           f"Release `{release}`: of the {len(fs)} benchmark files, {len(rows)} have a decoder faster than `decode()` "
           f"choosing the route ({l_open} of the {n_open} open files, {len(rows) - l_open} of the "
           f"{len(fs) - n_open} WG04 samples). ms, one image at a time.", "",
           "| file | data | decode() | route taken | GPU route | fastest other | its time | decode() slower by |",
           "|---|---|---|---|---|---|---|---|"]
    for f, a, route, g, (bm, bo) in rows:
        data = "WG04" if f["set"] in WG04 else "open"
        out.append(f"| {f['set']}/{f['file'].rsplit('.', 1)[0]} | {data} | {ms(a)} | {route.upper()} | {ms(g)} | "
                   f"{bo} | {ms(bm)} | {pct(a / bm - 1)} |")
    out += ["", MARK["losses"][1]]
    return "\n".join(out)


SINGLE = [("photo, 39 MP, RGB 8-bit, lossless", ("ladder-L-rgb8", "big_building.j2k")),
          ("photo, 39 MP, RGB 8-bit, lossy", ("ladder-Y-rgb8", "big_building.j2k")),
          ("photo, 39 MP, 16-bit gray, lossless", ("ladder-L-gray16", "big_building.j2k")),
          ("Sentinel-2 band B02, 121 MP, 15-bit, lossless, 121 tiles", ("satellite", "T33UWP_20230711T094549_B02.jp2")),
          ("Sentinel-2 true colour, 121 MP, RGB 8-bit, lossless, 1,849 tiles",
           ("satellite", "T33UWP_20230711T094549_TCI.jp2")),
          ("Sentinel-2 band B01, 3.4 MP, 15-bit, lossless, 100 tiles, 4×4 code-blocks",
           ("satellite", "T33UWP_20230711T094549_B01.jp2")),
          ("photo crop, 16 MP, RGB 8-bit, lossless", ("sizes", "16MP.j2k")),
          ("photo crop, 4 MP, RGB 8-bit, lossless", ("sizes", "4MP.j2k")),
          ("photo crop, 1 MP, RGB 8-bit, lossless", ("sizes", "1MP.j2k")),
          ("photo crop, 0.25 MP, RGB 8-bit, lossless", ("sizes", "0.25MP.j2k")),
          ("photo crop, 16 MP, RGB 8-bit, lossy", ("sizes-lossy", "16MP.j2k")),
          ("photo crop, 4 MP, RGB 8-bit, lossy", ("sizes-lossy", "4MP.j2k")),
          ("photo crop, 1 MP, RGB 8-bit, lossy", ("sizes-lossy", "1MP.j2k")),
          ("photo crop, 0.25 MP, RGB 8-bit, lossy", ("sizes-lossy", "0.25MP.j2k")),
          ("photo crop, 0.06 MP, RGB 8-bit, lossy", ("sizes-lossy", "0.0625MP.j2k"))]
ROUTE_MARK = {"gpu": "", "cpu": " (CPU)", "cpu1": " (CPU, 1 thread)"}


def _bold_min(vals):
    """Format a row of ms values (None: not measured), the smallest in bold."""
    best = min(v for v in vals if v is not None)
    return [("—" if v is None else f"**{ms(v)}**" if v == best else ms(v)) for v in vals]


def single_table(release):
    """The white paper's one-image table: decode() (with the route it took), the GPU route forced, nvJPEG2000,
    OpenJPEG on 8 threads and on 1; fastest in bold, the forced GPU route not ranked."""
    fs = {(f["set"], f["file"]): f for f in load(release)}
    out = [MARK["single"][0], "",
           f"Release `{release}`; ms per image. decode(): \"(CPU)\" marks a file it sent to OpenJPEG on all CPU "
           f"threads, \"(CPU, 1 thread)\" on one. Fastest in bold; the forced GPU route is shown for reference and not "
           f"ranked.", "",
           "| image | decode() | GPU route forced | nvJPEG2000 | OpenJPEG, 8 threads | OpenJPEG, 1 thread |",
           "|---|---|---|---|---|---|"]
    marked = False
    for name, k in SINGLE:
        if k not in fs:
            continue
        d = _with_nvj_best(release, fs[k])
        get = lambda dec: d[dec]["ms"] if "ms" in d.get(dec, {}) else None    # noqa: E731
        a, n, o8, o1 = _bold_min([get(A), get(N), get(O8), get(O1)])
        if d[N].get("path"):
            n, marked = n + " †", True
        out.append(f"| {name} | {a}{ROUTE_MARK.get(d[A].get('route', 'gpu'), '')} | {ms(d[G]['ms'])} | {n} | {o8} | "
                   f"{o1} |")
    if marked:
        out += ["", "† nvJPEG2000's fastest path measured on this file (bench/nvj_paths.py: nvjpeg2kDecode, "
                    "nvjpeg2kDecodeImage, or nvjpeg2kDecodeTile on 1 to 16 threads), lower than its single "
                    "nvjpeg2kDecode call."]
    out += ["", MARK["single"][1]]
    return "\n".join(out)


def host_table(release):
    """The same files with the result in host memory: decode(to_host=True), nvJPEG2000 plus its copy to the host,
    OpenJPEG as above, and the output type decode(to_host=True) returns."""
    fs = {(f["set"], f["file"]): f for f in load(release)}
    out = [MARK["host"][0], "",
           f"Release `{release}`; ms per image, the samples in host memory; nvJPEG2000 through its single "
           f"nvjpeg2kDecode call, then the copy. Fastest in bold.", "",
           "| image | decode(to_host=True) | nvJPEG2000 + copy to host | OpenJPEG, 8 threads | OpenJPEG, 1 thread | "
           "output type |",
           "|---|---|---|---|---|---|"]
    for name, k in SINGLE:
        if k not in fs:
            continue
        f, d = fs[k], fs[k]["decoders"]
        get = lambda dec: d[dec]["ms"] if "ms" in d.get(dec, {}) else None    # noqa: E731
        ah, nh, o8, o1 = _bold_min([get(AH), get(NH), get(O8), get(O1)])
        typ = "uint8" if f["prec"] <= 8 else "uint16" if f["prec"] <= 16 else "int32"
        out.append(f"| {name} | {ah}{ROUTE_MARK.get(d[AH].get('route', 'gpu'), '')} | {nh} | {o8} | {o1} | {typ} |")
    out += ["", MARK["host"][1]]
    return "\n".join(out)


def ips(v):
    return f"{v:,.0f}" if v >= 10 else f"{v:.1f}"


def threads_words(nv):
    """The worker thread counts nvJPEG2000 ran on in batch_nvj.json, in words ("2, 4, 8 and 16")."""
    ns = sorted({int(k.split("_")[1]) for r in nv.values() for k in r
                 if k.startswith("nvjpeg2k_") and k.endswith("_threads_ips")})
    return ", ".join(map(str, ns[:-1])) + f" and {ns[-1]}" if len(ns) > 1 else str(ns[0]) if ns else "no"


def batch_table(release):
    """Images per second, 64 different crops per size (bench/batch_bench.py): decode_batch, one decode() per image,
    nvJPEG2000 (the faster of 2 and 4 decoders on parallel streams; one call per image), OpenJPEG (8 images at once on
    8 threads); best in bold; how many of nvJPEG2000's 64 results were identical."""
    base = os.path.join(ROOT, "bench", "results", release)
    ours = json.load(open(os.path.join(base, "batch.json")))
    nv = {r["dir"]: r for r in json.load(open(os.path.join(base, "batch_nvj.json")))}
    out = [MARK["batch"][0], "",
           f"Release `{release}`; images per second, 64 different crops per size in one call; best in bold. "
           f"nvJPEG2000 0.12.0's header (nvjpeg2k.h) declares no call that decodes more than one image, so it ran "
           f"{threads_words(nv)} decoders on parallel CUDA streams (the fastest shown) and, separately, one call per "
           f"image.", "",
           "| images | decode_batch | one decode() per image | nvJPEG2000, decoders on parallel streams | "
           "nvJPEG2000, one call per image | OpenJPEG, 8 images at once on 8 threads | nvJPEG2000 identical |",
           "|---|---|---|---|---|---|---|"]
    for r in ours:
        n = nv.get(r["dir"], {})
        par = max((v for k, v in n.items() if k.startswith("nvjpeg2k_") and k.endswith("_threads_ips")), default=None)
        vals = [r["gpu_batch_ips"], r["gpu_one_call_each_ips"], par, n.get("nvjpeg2k_one_call_each_ips"),
                r["openjpeg_pool_ips"]]
        best = max(v for v in vals if v is not None)
        cells = ["—" if v is None else f"**{ips(v)}**" if v == best else ips(v) for v in vals]
        kind = "lossless" if r["dir"].startswith("L-") else "lossy"
        mp = f"{r['mp']:.2g}" if r["mp"] >= 0.1 else f"{r['mp']:.2f}"
        same = f"{n['nvjpeg2k_identical']}/{r['batch']}" if "nvjpeg2k_identical" in n else "—"
        out.append(f"| {mp} MP {kind} | " + " | ".join(cells) + f" | {same} |")
    out += ["", MARK["batch"][1]]
    return "\n".join(out)


STAGES = ("host", "t2", "gather", "t1", "dwt", "finish")


def stages_table(release):
    """Per stage on the GPU route, ms (bench/stage_profile.py: CUDA events around each stage, which adds
    synchronisation, so the stages sum to more than the plain decode)."""
    s = json.load(open(os.path.join(ROOT, "bench", "results", release, "stage_ours.json")))
    out = [MARK["stages"][0], "",
           f"Release `{release}`; ms, median of the profiled decodes. Each stage is timed with CUDA events and a "
           f"synchronisation, so the stages add up to more than the plain decode in the last column.", "",
           "| image | host | Tier-2 | gather | Tier-1 | wavelet | colour and output | sum | plain decode |",
           "|---|---|---|---|---|---|---|---|---|"]
    for f in s["files"]:
        p = f["file"].replace("\\", "/")
        kind = "lossy" if "/Y-" in p or "-Y-" in p else "lossless"
        name = f"{'photo' if 'ladder' in p else 'photo crop'}, {f['mp']:.2g} MP, RGB 8-bit, {kind}"
        sec = f["sections_ms"]
        out.append(f"| {name} | " + " | ".join(ms(sec[k]) for k in STAGES) +
                   f" | {ms(sum(sec[k] for k in STAGES))} | {ms(f['plain_ms'])} |")
    out += ["", MARK["stages"][1]]
    return "\n".join(out)


GATE_MODES = [("native", "Tier-2 on the native helper (the default)"), ("native2", "the same, a second run"),
              ("t2serial", "the native helper on one thread"), ("gput2", "Tier-2 on the GPU"),
              ("batch", "batches of 16"), ("batchall", "every file in one batch"),
              ("batchhost", "batches, each result copied to the host as it is done"),
              ("tohost", "one at a time, copied to the host"),
              ("t1shared", "Tier-1 forced: shared memory, compact passes"),
              ("t1shared_opj", "Tier-1 forced: shared memory, OpenJPEG's pass copies"),
              ("t1wpb", "Tier-1 forced: one code-block per warp, queued"),
              ("t1wpb8", "Tier-1 forced: eight code-blocks per warp"),
              ("t1global", "Tier-1 forced: 32 code-blocks per warp"),
              ("head64", "Tier-1: the largest code-blocks on a second kernel, every eligible lossy decode"),
              ("dwtlines", "wavelet columns: one thread per column"), ("dwtcopy", "wavelet columns: copied back per level"),
              ("cap2g", "planned as a 2 GB card"), ("cap2g_batch", "planned as a 2 GB card, batches"),
              ("cap2g_batchhost", "planned as a 2 GB card, batches copied to the host")]


def gates_table(release):
    """Every gate mode of the release's round (gates_round*.json): identical / declined / different or failed."""
    import glob
    p = sorted(glob.glob(os.path.join(ROOT, "bench", "results", release, "gates_round*.json")))[-1]
    g = json.load(open(p))
    out = [MARK["gates"][0], "",
           f"Release `{release}`, `{os.path.basename(p)}`: every mode over the whole corpus. Different or failed: a "
           f"sample, size or offset that differs, a crash, a file the GPU decodes but OpenJPEG rejects, or a file "
           f"identical in the previous round and not now.", "",
           "| mode | files | identical | declined | different or failed |", "|---|---|---|---|---|"]
    names = dict(GATE_MODES)
    for k in [m for m, _ in GATE_MODES if m in g["modes"]] + sorted(set(g["modes"]) - set(names)):
        m = g["modes"][k]
        st = m["by_status"]
        bad = sum(v for s, v in st.items() if s not in ("identical", "declined")) + m["regressions"]
        out.append(f"| {names.get(k, k)} | {m['files']:,} | {st.get('identical', 0):,} | {st.get('declined', 0):,} | "
                   f"{bad} |")
    out += ["", MARK["gates"][1]]
    return "\n".join(out)


MEMORY = "memory_20261130"           # bench/mem_peak.py at step 15b: the newest GPU memory measurement
MEMORY_ROWS = [("photo crop, 1 MP, RGB 8-bit, lossless", "1MP.j2k", 1543489),
               ("photo crop, 4 MP, RGB 8-bit, lossless", "4MP.j2k", 6253481),
               ("photo crop, 16 MP, RGB 8-bit, lossless", "16MP.j2k", 22970130),
               ("photo, 39 MP, RGB 8-bit, lossless", "big_building.j2k", 52107713),
               ("photo, 39 MP, RGB 8-bit, lossy", "big_building.j2k", 5857703),
               ("Sentinel-2 band B01, 3.4 MP, 4×4 code-blocks", "T33UWP_20230711T094549_B01.jp2", 1601840),
               ("Sentinel-2 band B02, 121 MP, 15-bit", "T33UWP_20230711T094549_B02.jp2", 44854195),
               ("Sentinel-2 true colour, 121 MP, RGB 8-bit", "T33UWP_20230711T094549_TCI.jp2", 66494744),
               ("Library of Congress map, 160 MP, RGB 8-bit", "pm009750.jp2", 31416582)]


def memory_table(release):
    """GPU memory one decode needs (bench/mem_peak.py, MEMORY): CuPy's peak during the first decode of the file, the
    library's own estimate (what the budget checks), and the decoded output alone: the release's memory.json
    (bench/reproduce.py's memory stage), or the step 15b measurement for releases without one."""
    own = os.path.join(ROOT, "bench", "results", release, "memory.json")
    src = (f"`{release}`" if os.path.isfile(own) else f"`{MEMORY}` (step 15b code)")
    p = own if os.path.isfile(own) else os.path.join(ROOT, "bench", "results", MEMORY, "peak_vs_estimate.json")
    rows = {(os.path.basename(r["file"]), r["data"]): r for r in json.load(open(p))["files"]}
    out = [MARK["memory"][0], "",
           f"{src}, `bench/mem_peak.py`; MB of GPU memory for one decode: the peak CuPy allocated "
           f"during the first decode, the library's estimate (what it checks against the budget, 80% of the free "
           f"memory), and the decoded samples alone.", "",
           "| image | peak | estimate | the samples alone |", "|---|---|---|---|"]
    for name, f, data in MEMORY_ROWS:
        r = rows[(f, data)]
        out.append(f"| {name} | {r['peak_first_mb']:,.0f} | {r['estimate_mb']:,.0f} | {r['output_mb']:,.0f} |")
    out += ["", MARK["memory"][1]]
    return "\n".join(out)


for _n in ("single", "host", "batch", "stages", "gates", "memory"):
    MARK[_n] = (f"<!-- {_n}-table:start -->", f"<!-- {_n}-table:end -->")
TABLES = {"main": main_table, "losses": losses_table, "single": single_table, "host": host_table,
          "batch": batch_table, "stages": stages_table, "gates": gates_table, "memory": memory_table}


def apply(release, path, check):
    s = open(path, encoding="utf-8").read()
    bad, found = [], 0
    for name, fn in TABLES.items():
        st, en = MARK[name]
        m = re.search(re.escape(st) + r".*?" + re.escape(en), s, re.S)
        if not m:
            continue
        found += 1
        t = fn(release)
        if check:
            if m.group(0) != t:
                bad.append(f"{path}: the {name} table is not {release}'s (python tools/readme_tables.py {release} {path})")
        else:
            s = s[:m.start()] + t + s[m.end():]
    if not check and found:
        open(path, "w", encoding="utf-8", newline="").write(s)
    return found, bad


def main():
    a = sys.argv[1:]
    release, check = a[0], "--check" in a
    bad = []
    for p in [x for x in a[1:] if x != "--check"]:
        found, b = apply(release, p, check)
        bad += b
        print(f"{p}: {found} table(s) {'checked' if check else 'written'} from {release}")
    for b in bad:
        print(b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
