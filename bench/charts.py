"""Charts from bench/bench.py and bench/batch_bench.py results, to the project's chart rules.

python bench/charts.py --bench <bench json> [--batch <batch json>] [--batch-nvj <json>] [--release <dir>]
                       [--medical <dir>] --out <dir>

--release: a release folder (its sat_batch_*.json give the Sentinel-2 product chart, its nvj_paths.json nvJPEG2000's
fastest measured path on the files it timed); --medical: the medical series results folder (series_ours.json,
ours_series.json, nvj_series.json give the series chart). Headline charts use the open benchmark set only (the WG04
samples, licence not stated, are reported in tables, not charts).

Values come from tools/doc_numbers.py, the functions the claims and tables use: nvJPEG2000's time on a file is its
fastest measured path (nvj_how), a product's OpenJPEG time is its faster mode (batch_how). Every chart's bars and the
SHA-256 of its PNG go to <out>/values.json; doc_numbers.py fails when docs/images holds a chart that is not the
release's, or when a recorded bar differs from the value it computes.

Rules: linear axes first (a log-x version of the speed-by-size charts is kept as a secondary overview); every bar named, the name white bold inside the bar (or dark after a short bar); the value in
a font about 1.35x larger and extra bold; a yellow "Lower is better" / "Higher is better" badge (fill #f6d32d,
1.5 px #1d1d1b border, #1d1d1b bold text) under the title; axis labels with units; contrast at least 5:1 for white
text on the fills and 4.5:1 for dark text on white (checked below); no overlapping text (checked after drawing).
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import doc_numbers as dn                              # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

COLORS = {
    "exact-gpu-jpeg2000": "#1c4f8f",
    "exact-gpu-jpeg2000, decode()": "#1a5fb4",
    "batch": "#1a5fb4",
    "one call each": "#1c4f8f",
    "nvJPEG2000": "#277a4c",
    "nvJPEG2000 each": "#277a4c",
    "nvJPEG2000 streams": "#1e6b40",
    "OpenJPEG, 8 threads": "#3d3846",
    "OpenJPEG pool": "#3d3846",
    "OpenJPEG 8T each": "#5e5c64",
    "OpenJPEG, 1 thread": "#6b6965",
    "Pillow": "#865e3c",
    "product ours": "#1a5fb4",
    "product nvj": "#277a4c",
    "product opj": "#3d3846",
    "product opj each": "#3d3846",
}
LABEL = {
    "exact-gpu-jpeg2000": "exact-gpu-jpeg2000, GPU route forced",
    "exact-gpu-jpeg2000, decode()": "exact-gpu-jpeg2000 (auto route)",
    "nvJPEG2000": "nvJPEG2000 0.12, GTX 1070",
    "OpenJPEG, 8 threads": "OpenJPEG 2.5.4, 8 CPU threads",
    "OpenJPEG, 1 thread": "OpenJPEG 2.5.4, 1 CPU thread",
    "Pillow": "Pillow 13 (OpenJPEG 2.5.4 inside)",
    "batch": "exact-gpu-jpeg2000, decode_batch of 64",
    "one call each": "exact-gpu-jpeg2000, one decode() per image",
    "nvJPEG2000 streams": "nvJPEG2000, decoders on parallel streams",
    "OpenJPEG pool": "OpenJPEG 2.5.4, 8 images at once on 8 threads",
    "OpenJPEG 8T each": "OpenJPEG 2.5.4, 8 threads on each image",
    "nvJPEG2000 each": "nvJPEG2000 0.12, one call per image",
    "product ours": "exact-gpu-jpeg2000, one decode_batch call",
    "product nvj": "nvJPEG2000 0.12, its fastest way measured",
    "product opj": "OpenJPEG 2.5.4, all CPU threads, one file each",
    "product opj each": "OpenJPEG 2.5.4, all CPU threads on each file",
}
VALUES = {}          # chart file name -> {"sha256", "bars"}: written to <out>/values.json
PENDING = []         # the bars of the chart being drawn
USE_RELEASE = False  # True when --release is given: doc_numbers reads that folder


def saved(path):
    """Record a written chart: its PNG's SHA-256 and the bars its function recorded."""
    VALUES[os.path.basename(path)] = dict(sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
                                          bars=list(PENDING))
    PENDING.clear()


def nvj_value(r):
    """nvJPEG2000's time on a benchmark file and how: its fastest measured path (doc_numbers.nvj_how)."""
    if USE_RELEASE:
        return dn.nvj_how(dn.CURRENT, (r["set"], r["file"]), r["decoders"])
    return r["decoders"]["nvJPEG2000"]["ms"], "nvjpeg2kDecode"


def set_labels(machine):
    """Name the decoders from the run's own record (GPU, thread count, versions), not from this file."""
    gpu = machine.get("gpu", "GPU").replace("NVIDIA GeForce ", "")
    ver = str(machine.get("openjpeg", "?"))
    nvj = str(machine.get("nvjpeg2k", "?"))
    nvj = nvj if not nvj.startswith("unavailable") else "?"
    th = (machine.get("routes") or {}).get("cpu_threads") or os.cpu_count()
    pil = str(machine.get("pillow", "?")).split(".")[0]
    LABEL.update({
        "exact-gpu-jpeg2000": f"exact-gpu-jpeg2000, GPU route forced",
        "exact-gpu-jpeg2000, decode()": "exact-gpu-jpeg2000, auto route",
        "nvJPEG2000": f"nvJPEG2000 {nvj}, {gpu}",
        "OpenJPEG, 8 threads": f"OpenJPEG {ver}, {th} CPU threads",
        "OpenJPEG, 1 thread": f"OpenJPEG {ver}, 1 CPU thread",
        "Pillow": f"Pillow {pil} (OpenJPEG {machine.get('pillow_openjpeg', '?')} inside)",
        "OpenJPEG pool": f"OpenJPEG {ver}, {th} images at once on {th} threads",
        "OpenJPEG 8T each": f"OpenJPEG {ver}, {th} threads on each image",
        "nvJPEG2000 each": f"nvJPEG2000 {nvj}, one call per image",
        "nvJPEG2000 streams": f"nvJPEG2000 {nvj}, decoders on parallel streams",
    })


INK = "#1d1d1b"
BADGE = "#f6d32d"
NAME_PT, VALUE_PT, NOTE_PT = 11, 14.8, 10.5


def _lum(hexc):
    c = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    la, lb = sorted([_lum(a), _lum(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


for _k, _c in COLORS.items():
    assert contrast(_c, "#ffffff") >= 5.0, (_k, round(contrast(_c, "#ffffff"), 2))
assert contrast(INK, "#ffffff") >= 4.5 and contrast(INK, BADGE) >= 4.5


def add_badge(fig, y, text):
    fig.text(0.012, y, text, ha="left", va="center", fontsize=11.5, fontweight="bold", color=INK,
             bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.7", facecolor=BADGE, edgecolor=INK, linewidth=1.5))


def _width_px(fig, text, size, weight):
    t = fig.text(0, 0, text, fontsize=size, fontweight=weight)
    w = t.get_window_extent(fig.canvas.get_renderer()).width
    t.remove()
    return w


def check_no_overlap(fig):
    """Every text's drawn box against every other's, in pixels: raise if two overlap."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    skip = set()
    for ax in fig.axes:                          # tick labels of ticks outside the view are kept but not drawn
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    skip.update((id(tick.label1), id(tick.label2)))
            for tick in axis.get_minor_ticks():
                skip.update((id(tick.label1), id(tick.label2)))
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in skip or not t.get_visible() or not t.get_text().strip():
            continue
        b = matplotlib.text.Text.get_window_extent(t, r)      # (the text only, not an annotation's leader line)
        if b.width > 0 and b.height > 0:
            boxes.append((t.get_text(), b))
    W, H = fig.canvas.get_width_height()
    for t, b in boxes:
        if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1:
            raise AssertionError(f"off the canvas: {t!r} {b}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a.x0 < b.x1 - 1 and b.x0 < a.x1 - 1 and a.y0 < b.y1 - 1 and b.y0 < a.y1 - 1:
                raise AssertionError(f"overlap: {boxes[i][0]!r} {a} and {boxes[j][0]!r} {b}")


def bar_panels(path, title, badge, panels, xlabel, fig_w=13.0):
    """panels: [(heading, [(key, value, value_text, note)])]; one horizontal bar chart per panel, linear x."""
    row_h = 0.52
    nrows = max(len(b) for _, b in panels)
    fig_h = 1.35 + sum(len(b) * row_h + 1.05 for _, b in panels)
    fig, axes = plt.subplots(len(panels), 1, figsize=(fig_w, fig_h), squeeze=False, dpi=110,
                             gridspec_kw=dict(height_ratios=[len(b) for _, b in panels]))
    fig.text(0.012, 1 - 0.3 / fig_h, title, ha="left", va="center", fontsize=17, fontweight="bold", color=INK)
    add_badge(fig, 1 - 0.78 / fig_h, badge)
    fig.subplots_adjust(left=0.012, right=0.968, top=1 - 1.25 / fig_h, bottom=0.55 / fig_h,
                        hspace=1.05 / (nrows * row_h))
    fig.canvas.draw()
    for ax, (heading, bars) in zip(axes[:, 0], panels):
        vals = [b[1] for b in bars]
        vmax = max(vals)
        ys = list(range(len(bars)))[::-1]
        ax.barh(ys, vals, height=0.8, color=[COLORS[b[0]] for b in bars])
        ax.set_xlim(0, vmax)
        ax.set_ylim(-0.55, len(bars) - 0.45)
        ax.set_yticks([])
        ax.set_title(heading, loc="left", fontsize=13, fontweight="bold", color=INK, pad=5)
        ax.set_xlabel(xlabel, fontsize=10.5, color=INK, labelpad=3)
        ax.tick_params(axis="x", labelsize=10, colors=INK)
        if vmax >= 5:                                                                     # whole-number ticks
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=8, integer=True))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        else:                                                                             # a short axis: tenths
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        fig.canvas.draw()
        ax_w = ax.get_window_extent().width
        pad = 8

        def outside_px(v, ppu, key, value, note):
            """Pixels of text placed after the bar's end (0 when everything fits inside the bar)."""
            w_name = _width_px(fig, LABEL[key], NAME_PT, "bold")
            w_val = _width_px(fig, value, VALUE_PT, "bold")
            w_note = _width_px(fig, note, NOTE_PT, "normal") if note else 0
            bar_px = v * ppu
            if bar_px >= w_name + w_val + w_note + 5 * pad:
                return 0
            if bar_px >= w_name + w_val + 3 * pad:
                return pad + w_note if note else 0
            return pad + w_name + 16 + w_val + (18 + w_note if note else 0)

        xmax = vmax                     # widen the (linear) axis until every bar's outside text ends inside it
        for _ in range(6):
            ppu = ax_w / xmax
            need = max(v * ax_w / max(ax_w - outside_px(v, ppu, k, val, nt), 1) for k, v, val, nt in bars)
            if need <= xmax * 1.0001:
                break
            xmax = need
        if xmax > vmax:
            ax.set_xlim(0, xmax)
            fig.canvas.draw()
        ppu = ax_w / xmax
        for y, (key, v, value, note) in zip(ys, bars):
            label = LABEL[key]
            w_name = _width_px(fig, label, NAME_PT, "bold")
            w_val = _width_px(fig, value, VALUE_PT, "bold")
            w_note = _width_px(fig, note, NOTE_PT, "normal") if note else 0
            bar_px = v * ppu
            pad = 8
            if bar_px >= w_name + w_val + w_note + 5 * pad:
                ax.text(pad / ppu, y, label, va="center", ha="left", fontsize=NAME_PT, fontweight="bold", color="white")
                ax.text(v - pad / ppu, y, value, va="center", ha="right", fontsize=VALUE_PT, fontweight="bold",
                        color="white")
                if note:
                    ax.text(v - (w_val + 2.5 * pad) / ppu, y, note, va="center", ha="right", fontsize=NOTE_PT,
                            color="white")
            elif bar_px >= w_name + w_val + 3 * pad:
                ax.text(pad / ppu, y, label, va="center", ha="left", fontsize=NAME_PT, fontweight="bold", color="white")
                ax.text(v - pad / ppu, y, value, va="center", ha="right", fontsize=VALUE_PT, fontweight="bold",
                        color="white")
                if note:
                    ax.text(v + pad / ppu, y, note, va="center", ha="left", fontsize=NOTE_PT, color=INK)
            else:
                x = v + pad / ppu
                for txt, size, weight, gap in ((label, NAME_PT, "bold", 16), (value, VALUE_PT, "bold", 18),
                                               (note, NOTE_PT, "normal", 0)):
                    if not txt:
                        continue
                    t = ax.text(x, y, txt, va="center", ha="left", fontsize=size, fontweight=weight, color=INK)
                    fig.canvas.draw()
                    x1 = t.get_window_extent(fig.canvas.get_renderer()).x1
                    x = ax.transData.inverted().transform((x1 + gap, 0))[0]
    check_no_overlap(fig)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    saved(path)


def _ms_text(ms):
    return f"{ms:,.0f} ms" if ms >= 100 else f"{ms:.1f} ms" if ms >= 10 else f"{ms:.2f} ms"


def decode_time_chart(res, path, title, picks, order, ref_key="OpenJPEG, 8 threads"):
    files = {(r["set"], r["file"]): r for r in res["files"]}
    panels = []
    for k, heading in picks:
        r = files.get(k)
        if r is None:
            continue
        ref = r["decoders"][ref_key]["ms"]
        bars = []
        for d in order:
            v = r["decoders"].get(d, {})
            if "ms" not in v:
                continue
            ms, how = (nvj_value(r) if d == "nvJPEG2000" else (v["ms"], None))
            PENDING.append(dict(set=r["set"], file=r["file"], decoder=d, ms=ms))
            if d == ref_key:
                note = "the CPU's best for one image"
            else:
                f = ref / ms
                note = ("about equal to OpenJPEG on all threads" if 1 / 1.05 < f < 1.05 else
                        f"{f:.1f}x faster than OpenJPEG on all threads" if f >= 1 else
                        f"{1 / f:.1f}x slower than OpenJPEG on all threads")
            if not v.get("identical", True):
                note += ("; converts the samples to its own pixel mode" if d == "Pillow"
                         else f"; not identical (up to {v.get('max_diff', '?')} off)")
            if d == "exact-gpu-jpeg2000, decode()" and v.get("route") == "cpu":
                note = "took the CPU route (OpenJPEG)"
            if how and how != "nvjpeg2kDecode":
                note = f"its fastest path measured: {how}; " + note
            bars.append((d, ms, _ms_text(ms), note))
        panels.append((heading, bars))
    bar_panels(path, title, "↓ Lower is better", panels, "decode time, milliseconds per image")


def speed_chart(res, path, title, set_name, xkey="mp", xlabel="image size, megapixels", order=None, end_note=None,
                logx=False):
    """Megapixels per second against size (or bits per pixel), linear axes (logx: a log x axis, for the overview of
    the small sizes), line labels at the right end."""
    rows = sorted((r for r in res["files"] if r["set"] == set_name), key=lambda r: r[xkey])
    if not rows:
        print("no rows for", set_name)
        return
    order = order or ["exact-gpu-jpeg2000, decode()", "nvJPEG2000", "OpenJPEG, 8 threads", "OpenJPEG, 1 thread"]
    fig, ax = plt.subplots(figsize=(13.0, 7.4), dpi=110)
    fig.text(0.012, 0.965, title, ha="left", va="center", fontsize=16, fontweight="bold", color=INK)
    add_badge(fig, 0.912, "↑ Higher is better")
    fig.subplots_adjust(left=0.075, right=0.72, top=0.86, bottom=0.10)
    ends = []
    xmax = max(r[xkey] for r in rows)
    ymax = 0
    for d in order:
        pts = [(r[xkey], r["mp"] / ((nvj_value(r)[0] if d == "nvJPEG2000" else r["decoders"][d]["ms"]) / 1e3))
               for r in rows if "ms" in r["decoders"].get(d, {})]
        PENDING.extend(dict(set=r["set"], file=r["file"], decoder=d,
                            ms=nvj_value(r)[0] if d == "nvJPEG2000" else r["decoders"][d]["ms"])
                       for r in rows if "ms" in r["decoders"].get(d, {}))
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[d], linewidth=3, marker="o", markersize=6)
        ends.append((pts[-1][1], d, pts[-1][0]))
        ymax = max(ymax, max(p[1] for p in pts))
    xmin = min(r[xkey] for r in rows)
    if logx:
        ax.set_xscale("log")              # (the badge and axis say which scale; the title names it too)
        ax.set_xlim(xmin / 1.25, xmax * 1.25)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    else:
        ax.set_xlim(0, xmax * 1.03)
    ax.set_ylim(0, ymax * 1.08)
    ax.set_xlabel(xlabel, fontsize=12, color=INK)
    ax.set_ylabel("decode speed, megapixels per second", fontsize=12, color=INK)
    ax.tick_params(labelsize=11, colors=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#d6d6d6", linewidth=0.8)
    ends.sort()
    fig.canvas.draw()
    gap = 64 * ax.get_ylim()[1] / ax.get_window_extent().height          # a two-line label block: 64 px
    placed = []
    xl = xmax * (1.5 if logx else 1.06)
    for yv, d, xe in ends:
        y = yv
        for p in placed:
            if abs(y - p) < gap:
                y = p + gap
        placed.append(y)
        ax.annotate(LABEL[d], xy=(xe, yv), xytext=(xl, y + gap * 0.23), textcoords="data", fontsize=11,
                    fontweight="bold", color=INK, va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=COLORS[d], lw=1.2, relpos=(0, 0.5), shrinkA=4))
        ax.text(xl, y - gap * 0.23, f"{yv:,.0f} MP/s" + (f" {end_note}" if end_note else ""),
                fontsize=VALUE_PT * 0.85, fontweight="bold", color=INK, va="center", clip_on=False)
    check_no_overlap(fig)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    saved(path)


def batch_chart(batch, path, title, prefix):
    panels = []
    for r in batch:
        if not r["dir"].startswith(prefix):
            continue
        ref = max(r["openjpeg_pool_ips"], r["openjpeg_all_threads_each_ips"])
        par = [v for k, v in r.items() if k.startswith("nvjpeg2k_") and k.endswith("_threads_ips") and v]
        bars = [("batch", r["gpu_batch_ips"]), ("one call each", r["gpu_one_call_each_ips"]),
                ("nvJPEG2000 streams", max(par) if par else None),
                ("nvJPEG2000 each", r.get("nvjpeg2k_one_call_each_ips")), ("OpenJPEG pool", r["openjpeg_pool_ips"]),
                ("OpenJPEG 8T each", r["openjpeg_all_threads_each_ips"])]
        out = []
        for k, v in bars:
            if v is None:
                continue
            PENDING.append(dict(dir=r["dir"], decoder=k, ips=v))
            note = ("the CPU's best" if k.startswith("OpenJPEG") and v == ref else
                    "about equal to OpenJPEG's best" if 1 / 1.05 < v / ref < 1.05 else
                    f"{v / ref:.1f}x OpenJPEG's best" if v >= ref else f"{ref / v:.1f}x slower than OpenJPEG's best")
            if k.startswith("nvJPEG2000") and r.get("nvjpeg2k_identical", 0) < r["batch"]:
                note += f"; identical on {r['nvjpeg2k_identical']} of {r['batch']}"
            out.append((k, v, f"{v:,.0f}/s", note))
        w = int(round((r["mp"] * 1e6 * 1.5) ** 0.5))
        panels.append((f"{r['mp']:.2g} MP ({w}×{int(round(w / 1.5))}), {r['batch']} different photo crops, "
                       f"{r['bpp']:.2f} bits per pixel", out))
    bar_panels(path, title, "↑ Higher is better", panels, "throughput, images per second")


WG04 = ("medical", "medical-lossy")       # DICOM WG04 samples: licence not stated, kept out of the headline charts


def exactness_chart(res, path):
    """Files identical to OpenJPEG, of the files each decoder decoded, lossless and lossy: the open set only."""
    lossy_sets = ("sizes-lossy", "ladder-Y-rgb8", "medical-lossy", "bpp-lossy")
    files = [r for r in res["files"] if r["set"] not in WG04]
    sets = {"Lossless (5/3)": [r for r in files if r["set"] not in lossy_sets],
            "Lossy (9/7)": [r for r in files if r["set"] in lossy_sets]}
    panels = []
    for name, rows in sets.items():
        bars = []
        for d in ("exact-gpu-jpeg2000", "nvJPEG2000", "Pillow"):
            got = [r["decoders"][d] for r in rows if "identical" in r["decoders"].get(d, {})]
            if not got:
                continue
            k = sum(1 for v in got if v["identical"])
            mx = max(v.get("max_diff", 0) or 0 for v in got)
            note = "every sample equal" if k == len(got) else \
                f"the others up to {mx:,} level{'' if mx == 1 else 's'} off"
            if d == "Pillow" and k < len(got):
                note = "the others converted to Pillow's own modes"
            bars.append((d, max(k, 0.001), f"{k} of {len(got)}", note))
        panels.append((f"{name}: {len(rows)} files of the open set (photos, satellite)", bars))
    bar_panels(path, "Files decoded identically to OpenJPEG 2.5.4", "↑ Higher is better", panels,
               "files whose every sample equals OpenJPEG's")


def product_chart(release_dir, path):
    """Whole Sentinel-2 products, seconds: one decode_batch call / nvJPEG2000's best worker-thread count / OpenJPEG on
    all CPU threads (tile_batch.py in the release)."""
    picks = [("sentinel2-T31TCJ-20240713-L1C", "L1C product T31TCJ: 13 bands and true colour, 722 MB"),
             ("sentinel2-T33UWP-20230711-L2A_R20m", "L2A product T33UWP, the 14 files at 20 m"),
             ("sentinel2-T33UWP-20230711-L2A_R60m", "L2A product T33UWP, the 15 files at 60 m")]
    panels = []
    for tag, heading in picks:
        o, ((best, nv_words), (opj, opj_words)) = dn.product_how(tag)
        same = sum(o["identical"])
        opj_key = "product opj" if opj == o["openjpeg_pool_s"] else "product opj each"
        bars = []
        for key, v, note in (("product ours", o["ours_batch_s"], f"{same} of {len(o['identical'])} files identical"),
                             ("product nvj", best, nv_words),
                             (opj_key, opj, "its faster mode")):
            PENDING.append(dict(product=tag, decoder=key, s=v))
            if key != "product opj":
                f = opj / v
                note = f"{f:.1f}x faster than OpenJPEG; " + note if f >= 1.05 else note
            bars.append((key, v, f"{v:.2f} s", note))
        panels.append((heading, bars))
    bar_panels(path, "Whole Sentinel-2 products: time to decode every file", "↓ Lower is better", panels,
               "seconds per product")


def series_chart(med_dir, path):
    """Whole DICOM series, lossless, slices per second: one decode_batch call / nvJPEG2000's best of 1-16 worker
    threads / OpenJPEG on all CPU threads (one slice and one thread each)."""
    ours = {r["dir"]: r for r in json.load(open(os.path.join(med_dir, "ours_series.json")))}
    nv = {r["dir"]: r for r in json.load(open(os.path.join(med_dir, "nvj_series.json")))}
    opj = {r["dir"].replace("\\", "/").split("medical-series/")[-1]: r
           for r in json.load(open(os.path.join(med_dir, "series_ours.json")))}
    picks = [("ct-lidc0001/L", "CT series, 133 slices of 512 x 512, signed 16-bit, lossless"),
             ("mr-upenn-t2/L", "MR series, 192 slices of 320 x 256, 16-bit, lossless"),
             ("mr-upenn-perf/L", "MR perfusion series, 900 slices of 128 x 128, 12-bit, lossless")]
    panels = []
    for name, heading in picks:
        g = ours[name]["ours_batch_ips"]
        nth, n = max(((k, v["ips"]) for k, v in nv[name].items() if k.startswith("nvj_") and k.endswith("_threads")),
                     key=lambda kv: kv[1])
        o = max(opj[name]["openjpeg_pool_ips"], opj[name]["openjpeg_all_threads_each_ips"])
        okey = "product opj" if o == opj[name]["openjpeg_pool_ips"] else "product opj each"
        same = "every slice identical" if opj[name].get("identical") else "NOT every slice identical"
        bars = [("product ours", g, f"{g:,.0f}/s", f"{g / o:.1f}x OpenJPEG; {same}"),
                ("product nvj", n, f"{n:,.0f}/s", f"{nth.split('_')[1]} worker threads"),
                (okey, o, f"{o:,.0f}/s", "its faster mode")]
        PENDING.extend(dict(series=name, decoder=k, ips=v) for k, v, _, _ in bars)
        panels.append((heading, bars))
    bar_panels(path, "Whole medical image series: slices decoded per second", "↑ Higher is better", panels,
               "slices per second")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--batch")
    ap.add_argument("--batch-nvj", help="the nvJPEG2000 half of a split batch run (batch_bench --decoders nvjpeg2000)")
    ap.add_argument("--release", help="a release folder: the Sentinel-2 product chart")
    ap.add_argument("--medical", help="the medical series results folder: the series chart")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.load(open(a.bench))
    global USE_RELEASE
    if a.release:
        dn.use_results(a.release)
        USE_RELEASE = True
    set_labels(res.get("machine", {}))
    os.makedirs(a.out, exist_ok=True)
    order = ["exact-gpu-jpeg2000, decode()", "nvJPEG2000", "OpenJPEG, 8 threads", "OpenJPEG, 1 thread", "Pillow"]
    decode_time_chart(res, os.path.join(a.out, "decode-time.png"),
                      "Lossless JPEG 2000 decode time, one image at a time", [
                          (("ladder-L-rgb8", "big_building.j2k"), "Photo, 39.1 MP, RGB 8-bit, lossless, one tile"),
                          (("satellite", "T33UWP_20230711T094549_B02.jp2"),
                           "Sentinel-2 band B02, 120.6 MP, 15-bit, lossless, 121 tiles"),
                          (("satellite", "T33UWP_20230711T094549_TCI.jp2"),
                           "Sentinel-2 true colour (TCI), 120.6 MP, RGB 8-bit, lossless, 1,849 tiles"),
                          (("sizes", "16MP.j2k"), "Photo crop, 16 MP, RGB 8-bit, lossless"),
                          (("sizes", "2MP.j2k"), "Photo crop, 2 MP, RGB 8-bit, lossless")], order)
    decode_time_chart(res, os.path.join(a.out, "decode-time-lossy.png"),
                      "Lossy (9/7) JPEG 2000 decode time, one image at a time", [
                          (("ladder-Y-rgb8", "big_building.j2k"), "Photo, 39.1 MP, RGB 8-bit, lossy, one tile"),
                          (("sizes-lossy", "16MP.j2k"), "Photo crop, 16 MP, RGB 8-bit, lossy"),
                          (("sizes-lossy", "2MP.j2k"), "Photo crop, 2 MP, RGB 8-bit, lossy")], order)
    decode_time_chart(res, os.path.join(a.out, "small-images.png"),
                      "Small images, one at a time: where the GPU route loses", [
                          (("sizes", "0.0625MP.j2k"), "Photo crop, 0.06 MP (306×204), RGB 8-bit, lossless"),
                          (("sizes", "0.25MP.j2k"), "Photo crop, 0.25 MP (612×408), RGB 8-bit, lossless"),
                          (("sizes", "1MP.j2k"), "Photo crop, 1 MP (1225×816), RGB 8-bit, lossless"),
                          (("sizes-lossy", "0.0625MP.j2k"), "Photo crop, 0.06 MP (306×204), RGB 8-bit, lossy")],
                      ["exact-gpu-jpeg2000", "exact-gpu-jpeg2000, decode()", "nvJPEG2000", "OpenJPEG, 8 threads",
                       "OpenJPEG, 1 thread"])
    speed_chart(res, os.path.join(a.out, "decode-speed-by-size.png"),
                "Lossless JPEG 2000 decode speed by image size (crops of one photo, RGB 8-bit)", "sizes",
                end_note="at 16 MP")
    speed_chart(res, os.path.join(a.out, "decode-speed-by-size-lossy.png"),
                "Lossy (9/7) JPEG 2000 decode speed by image size (crops of one photo, RGB 8-bit)", "sizes-lossy",
                end_note="at 16 MP")
    speed_chart(res, os.path.join(a.out, "decode-speed-by-size-log.png"),
                "Lossless decode speed by image size, log size axis (crops of one photo, RGB 8-bit)", "sizes",
                end_note="at 16 MP", logx=True)
    speed_chart(res, os.path.join(a.out, "decode-speed-by-size-lossy-log.png"),
                "Lossy (9/7) decode speed by image size, log size axis (crops of one photo, RGB 8-bit)",
                "sizes-lossy", end_note="at 16 MP", logx=True)
    speed_chart(res, os.path.join(a.out, "decode-speed-by-bpp.png"),
                "Lossy (9/7) decode speed by bits per pixel (one 4 MP photo crop at 11 rates, RGB 8-bit)",
                "bpp-lossy", xkey="bpp", xlabel="compressed size, bits per pixel", end_note="at 9.2 bpp")
    exactness_chart(res, os.path.join(a.out, "exactness.png"))
    if a.batch:
        batch = json.load(open(a.batch))
        if a.batch_nvj:
            nv = {r["dir"]: r for r in json.load(open(a.batch_nvj))}
            for r in batch:
                r.update({k: v for k, v in nv.get(r["dir"], {}).items() if k.startswith("nvjpeg2k")})
        batch_chart(batch, os.path.join(a.out, "batch-lossless.png"), "Many lossless images: throughput", "L-rgb8")
        batch_chart(batch, os.path.join(a.out, "batch-lossy.png"), "Many lossy (9/7) images: throughput", "Y-rgb8")
    if a.release:
        product_chart(a.release, os.path.join(a.out, "satellite-products.png"))
    if a.medical:
        series_chart(a.medical, os.path.join(a.out, "medical-series.png"))
    json.dump(dict(release=os.path.basename(os.path.normpath(a.release)) if a.release else None, charts=VALUES),
              open(os.path.join(a.out, "values.json"), "w", encoding="utf-8", newline=""), indent=1)
    print("wrote charts to", a.out)


if __name__ == "__main__":
    main()
