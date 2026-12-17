"""Makes the report figures from the benchmark results in results/.

Reads whichever of these exist:
  results/sweep.csv                    from scripts/sweep.py
  results/live_<backend>_<imgsz>.csv   from scripts/dashboard.py --live --timings-out
  results/prototype_frames.csv         from scripts/time_prototype.py
Saves PNGs to figures/ and a summary of the numbers to figures/summary.md.

Each implementation keeps the same color in every figure:
  GPU float blue, C++ all threads orange, C++ 1 thread aqua, Python yellow,
  GPU double magenta. Solid lines are PET with the spatial grid, dashed is brute force.

    python scripts/make_figures.py
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# color palette (light mode, colors next to each other checked for colorblind readers)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
BUDGET = 1000.0 / 30.0

IMPL = {  # key -> (label, color)
    "gpu": ("GPU (CUDA, float)", BLUE),
    "cpu_all": ("C++ (20 threads)", ORANGE),
    "cpu_1": ("C++ (1 thread)", AQUA),
    "python": ("Python (NumPy)", YELLOW),
    "gpu_double": ("GPU (CUDA, double)", MAGENTA),
}
ORDER = ("gpu", "cpu_all", "cpu_1", "python", "gpu_double")


def style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "font.family": "DejaVu Sans",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelcolor": TEXT2, "ytick.labelcolor": TEXT2,
        "legend.frameon": False, "legend.labelcolor": TEXT, "lines.linewidth": 2.0,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    })


def num_fmt(v, _=None):
    if v >= 1000:
        return f"{v / 1000:g}k"
    if v >= 1:
        return f"{v:g}"
    return f"{v:g}"


def ms_fmt(v, _=None):
    return f"{v:g}"


def load_sweep(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k not in ("input", "backend", "pet", "pacing"):
                    r[k] = float(v)
            r["threads"] = int(r["threads"])
            r["key"] = ("cpu_1" if r["threads"] == 1 else "cpu_all") if r["backend"] == "cpu" else r["backend"]
            rows.append(r)
    return rows


def pick(rows, key, pet="grid", pacing="tight", inp="synthetic"):
    s = sorted((r for r in rows if r["key"] == key and r["pet"] == pet and r["pacing"] == pacing
                and r["input"] == inp), key=lambda r: r["n"])
    return s


def titles(ax, title, sub=None):
    """Bold title with a gray subtitle line under it (the subtitle can have \n in it)."""
    lines = sub.count("\n") + 1 if sub else 0
    ax.set_title(title, pad=8 + 12 * lines)
    if sub:
        ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                    fontsize=8.5, color=TEXT2, va="bottom", ha="left")


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9, color=TEXT)


def loglog_axes(ax, ylabel="analytics time per frame (ms)"):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(num_fmt))
    ax.yaxis.set_major_formatter(FuncFormatter(ms_fmt))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("vehicles in view (synthetic grid, constant density)")
    ax.set_ylabel(ylabel)


def budget_line(ax):
    # goes in the legend so the label never sits on top of a line
    ax.axhline(BUDGET, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1, label="30 fps budget (33 ms per frame)")


def crossover(xa, ya, xb, yb):
    """First N (interpolated on a log scale) where line a drops below line b."""
    common = sorted(set(xa) & set(xb))
    da = dict(zip(xa, ya))
    db = dict(zip(xb, yb))
    prev = None
    for n in common:
        r = np.log(da[n] / db[n])
        if prev is not None and prev[1] >= 0 > r:
            n0, r0 = prev
            f = r0 / (r0 - r)
            return float(np.exp(np.log(n0) + f * (np.log(n) - np.log(n0))))
        prev = (n, r)
    return None


# ------------------------------------------------------------------ figures --

def fig_scaling(rows, out):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for key in ORDER:
        pet = "brute" if key == "python" else "grid"
        s = pick(rows, key, pet)
        if not s:
            continue
        x = [r["n"] for r in s]
        y = [r["total_ms_med"] for r in s]
        lab, col = IMPL[key]
        ax.plot(x, y, color=col, marker="o", ms=5, mec=SURFACE, mew=1.2, ls="--" if pet == "brute" else "-",
                label=lab + (", brute-force PET" if pet == "brute" else ""), zorder=3)
    loglog_axes(ax)
    ax.set_xlim(70, 90000)
    budget_line(ax)
    g, c = pick(rows, "gpu"), pick(rows, "cpu_all")
    xo = crossover([r["n"] for r in g], [r["total_ms_med"] for r in g], [r["n"] for r in c],
                   [r["total_ms_med"] for r in c])
    if xo:
        ax.axvline(xo, color=BLUE, lw=1, ls=":", zorder=1)
        ax.annotate(f"GPU faster than 20-thread C++\nfrom ~{xo:,.0f} vehicles", (xo, ax.get_ylim()[0]),
                    xytext=(5, 6), textcoords="offset points", va="bottom", fontsize=8.5, color=TEXT)
    titles(ax, "Analytics time per frame vs vehicle count",
           "kinematics + PET + TTC + heatmap, median of 90 frames; same spatial-grid algorithm "
                     "on CPU and GPU")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return xo


def fig_stages(rows, out):
    stages = (("kin_ms", "Kinematics"), ("pet_ms", "PET (spatial grid)"), ("ttc_ms", "TTC (spatial grid)"),
              ("heat_ms", "Heatmap"))
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.6), sharex=True)
    for ax, (st, name) in zip(axs.flat, stages):
        for key in ("gpu", "cpu_all", "cpu_1"):
            s = pick(rows, key)
            if not s:
                continue
            lab, col = IMPL[key]
            ax.plot([r["n"] for r in s], [max(r[st + "_med"], 1e-4) for r in s], color=col, marker="o", ms=4,
                    mec=SURFACE, mew=1, label=lab)
        loglog_axes(ax, "ms per frame")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("")
    for ax in axs[1]:
        ax.set_xlabel("vehicles in view")
    axs[0, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Time per stage", x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.text(0.01, 0.93, "CPU: wall time of the stage.  GPU: kernel time of the stage (cudaEvent); "
                         "uploads and bookkeeping are in the total only.", fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)


def fig_speedup(rows, out):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    g = {r["n"]: r["total_ms_med"] for r in pick(rows, "gpu")}
    for key, dy in (("cpu_1", 0), ("cpu_all", 0), ("python", 0)):
        pet = "brute" if key == "python" else "grid"
        s = [r for r in pick(rows, key, pet) if r["n"] in g]
        if not s:
            continue
        if key == "python":
            gb = {r["n"]: r["total_ms_med"] for r in pick(rows, "gpu", "brute")}
            s = [r for r in s if r["n"] in gb]
            x = [r["n"] for r in s]
            y = [r["total_ms_med"] / gb[r["n"]] for r in s]
            lab = "vs Python (both brute-force PET)"
        else:
            x = [r["n"] for r in s]
            y = [r["total_ms_med"] / g[r["n"]] for r in s]
            lab = "vs " + IMPL[key][0]
        col = IMPL[key][1]
        ax.plot(x, y, color=col, marker="o", ms=5, mec=SURFACE, mew=1.2, ls="--" if key == "python" else "-",
                label=lab)
        end_label(ax, x[-1], y[-1], f"{y[-1]:.0f}×" if y[-1] >= 10 else f"{y[-1]:.1f}×", dy)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(num_fmt))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.axhline(1, color=TEXT2, lw=1)
    ax.annotate("same speed", (ax.get_xlim()[1], 1), xytext=(-4, 4), textcoords="offset points", fontsize=8.5,
                color=TEXT2, ha="right")
    ax.set_xlabel("vehicles in view (synthetic grid)")
    ax.set_ylabel("GPU speedup (higher = GPU faster)")
    titles(ax, "GPU speedup over the CPU versions",
           "ratio of median analytics time per frame, GPU float; below 1× the CPU is faster")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_algorithm(rows, out):
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for key in ("gpu", "cpu_all", "cpu_1"):
        lab, col = IMPL[key]
        for pet, ls in (("brute", "--"), ("grid", "-")):
            s = pick(rows, key, pet)
            if not s:
                continue
            ax.plot([r["n"] for r in s], [r["pet_ms_med"] for r in s], color=col, ls=ls, marker="o", ms=4,
                    mec=SURFACE, mew=1, label=f"{lab}, {'brute force' if pet == 'brute' else 'spatial grid'}")
    loglog_axes(ax, "PET time per frame (ms)")
    budget_line(ax)
    titles(ax, "Algorithm vs hardware: PET brute force and spatial grid",
           "color = implementation, dashed = brute force (all pairs), solid = spatial grid "
                     "(nearby pairs only)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_pacing(rows, out):
    t = {r["n"]: r for r in pick(rows, "gpu")}
    p = {r["n"]: r for r in pick(rows, "gpu", pacing="paced")}
    ns = [n for n in sorted(p) if n in t]
    if not ns:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xi = np.arange(len(ns))
    wdt = 0.36
    for off, src, col, lab in ((-wdt / 2 - 0.01, t, BLUE, "back to back (benchmark loop)"),
                               (wdt / 2 + 0.01, p, ORANGE, "one frame every 33 ms (camera rate)")):
        v = [src[n]["total_ms_med"] for n in ns]
        bars = ax.bar(xi + off, v, wdt, color=col, label=lab, zorder=3)
        for b, val in zip(bars, v):
            ax.annotate(f"{val:.2f}", (b.get_x() + b.get_width() / 2, val), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(xi, [f"{int(n):,}" for n in ns])
    ax.set_xlabel("vehicles in view (synthetic grid)")
    ax.set_ylabel("GPU analytics time per frame (ms)")
    ax.grid(axis="x", visible=False)
    titles(ax, "Same GPU work, slower when the GPU idles between frames",
           "GPU float, spatial grid, median wall time of update(); idle gaps let the GPU lower its "
                     "clocks")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_real_backends(rows, out):
    real = [r for r in rows if r["input"] == "real"]
    if not real:
        return
    items = []
    for r in real:
        if r["key"] == "cpu_all" and r["threads"] not in (0,):
            pass
        name = {"python": "Python (NumPy)", "gpu": "GPU float", "gpu_double": "GPU double"}.get(r["backend"])
        if r["backend"] == "cpu":
            name = "C++ (1 thread)" if r["threads"] == 1 else ("C++ (4 threads)" if r["threads"] == 4
                                                                else "C++ (20 threads)")
        col = {"python": YELLOW, "gpu": BLUE, "gpu_double": MAGENTA}.get(r["backend"],
                                                                         AQUA if r["threads"] == 1 else ORANGE)
        if r["pacing"] == "paced":
            name += ", 30 fps pacing"
        items.append((name, r["total_ms_med"], col))
    items.sort(key=lambda i: i[1])
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(items) + 1.4))
    y = np.arange(len(items))[::-1]
    ax.barh(y, [i[1] for i in items], 0.62, color=[i[2] for i in items], zorder=3)
    for yy, (name, v, _) in zip(y, items):
        ax.annotate(f"{v * 1000:.0f} µs" if v < 1 else f"{v:.2f} ms", (v, yy), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, [i[0] for i in items])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(ms_fmt))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("analytics time per frame (ms, log scale)")
    n = real[0]["veh_per_frame"]
    titles(ax, f"Real video (4_min.mp4, ~{n:.0f} vehicles per frame)",
           "median over the whole video; at this density the CPU is faster than the GPU")
    ax.set_xlim(right=max(i[1] for i in items) * 4)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def load_live(results):
    out = {}
    for p in sorted(glob.glob(os.path.join(results, "live_*_*.csv"))):
        m = re.match(r"live_(\w+?)_(\d+)\.csv", os.path.basename(p))
        a = np.genfromtxt(p, delimiter=",", names=True)
        a = a[30:]   # skip the start (loading the model, starting CUDA)
        out[(m.group(1), int(m.group(2)))] = a
    return out


def fig_pipeline(live, out):
    if not live:
        return
    stages = (("decode_ms", "decode + resize", AQUA), ("detect_ms", "YOLO + tracker", BLUE),
              ("analytics_ms", "analytics", ORANGE), ("draw_ms", "drawing", YELLOW))
    keys = sorted(live, key=lambda k: (k[1], k[0] != "gpu"))
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(keys) + 2.2))
    y = np.arange(len(keys))[::-1]
    left = np.zeros(len(keys))
    for col_name, lab, col in stages:
        v = np.array([np.median(live[k][col_name]) for k in keys])
        ax.barh(y, v, 0.6, left=left, color=col, label=lab, edgecolor=SURFACE, linewidth=2, zorder=3)
        left += v
    xlab = max(float(left.max()), BUDGET)
    for yy, k in zip(y, keys):
        tot = np.median(live[k]["frame_ms"])
        ax.annotate(f"{tot:.1f} ms  ({1000 / tot:.0f} fps)", (xlab, yy), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    names = [f"{'GPU' if b == 'gpu' else 'C++ 4 thr'} analytics, YOLO imgsz {s}" for b, s in keys]
    ax.set_yticks(y, names)
    ax.axvline(BUDGET, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=4)
    ax.annotate("30 fps", (BUDGET, y[0] + 0.32), xytext=(0, 2), textcoords="offset points", fontsize=8.5,
                color=TEXT2, ha="center", va="bottom")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, xlab * 1.4)
    ax.set_xlabel("ms per frame (median)")
    titles(ax, "Live pipeline on 4_min.mp4, per stage",
           "headless dashboard (no display window), median over 1,800 frames")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_before_after(proto, live, out):
    if proto is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    fps = 30.0
    tp = proto["frame"] / fps
    # rolling median so you see the trend and not the frame to frame noise
    k = 15
    fm = np.array([np.median(proto["frame_ms"][max(0, i - k):i + 1]) for i in range(len(proto))])
    ax.plot(tp, fm, color=YELLOW, label="original prototype (pet_conflict_dashboard.py)")
    end_label(ax, tp[-1], fm[-1], f"{fm[-1] / 1000:.1f} s/frame")
    if live:
        key = ("gpu", 640) if ("gpu", 640) in live else sorted(live)[0]
        a = live[key]
        tl = a["frame"] / fps
        lm = np.array([np.median(a["frame_ms"][max(0, i - k):i + 1]) for i in range(len(a))])
        sel = tl <= max(tp[-1], 5)
        ax.plot(tl[sel], lm[sel], color=BLUE, label=f"new pipeline, GPU analytics (same model, imgsz {key[1]})")
        end_label(ax, tl[sel][-1], lm[sel][-1], f"{lm[sel][-1]:.0f} ms/frame", dy=-10)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axhline(BUDGET, color=TEXT2, lw=1, ls=(0, (4, 3)))
    ax.annotate("30 fps (real time)", (0, BUDGET), xytext=(4, 4), textcoords="offset points", fontsize=8.5,
                color=TEXT2)
    ax.set_xlabel("position in the video (s)")
    ax.set_ylabel("time per frame (ms, log scale)")
    titles(ax, "Before and after on the same footage",
           "rolling median of 15 frames, both headless.  The prototype keeps every track it has seen\n"
                     "and tests all pairs of them, so it slows down as the video plays")
    ax.legend(loc="center right", fontsize=8.5)
    ax.set_xlim(left=0, right=tp[-1] * 1.18)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_locked(rows, locked, out):
    """GPU float with the spatial grid: normal vs locked clocks, back to back and at camera speed."""
    if not locked:
        return
    series = (("default clocks, back to back", rows, "tight", BLUE),
              ("default clocks, 30 fps pacing", rows, "paced", ORANGE),
              ("locked clocks, back to back", locked, "tight", AQUA),
              ("locked clocks, 30 fps pacing", locked, "paced", YELLOW))
    data = [({r["n"]: r["total_ms_med"] for r in pick(src, "gpu", pacing=pc)}, lab, col)
            for lab, src, pc, col in series]
    ns = sorted(set.intersection(*[set(d) for d, _, _ in data]))
    if not ns:
        return
    fig, ax = plt.subplots(figsize=(9, 4.8))
    xi = np.arange(len(ns))
    wdt = 0.2
    for j, (d, lab, col) in enumerate(data):
        v = [d[n] for n in ns]
        bars = ax.bar(xi + (j - 1.5) * (wdt + 0.01), v, wdt, color=col, label=lab, zorder=3)
        for bb, val in zip(bars, v):
            ax.annotate(f"{val:.2f}", (bb.get_x() + bb.get_width() / 2, val), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7.5, color=TEXT)
    ax.set_xticks(xi, [f"{int(n):,}" for n in ns])
    ax.set_xlabel("vehicles in view (synthetic grid)")
    ax.set_ylabel("GPU analytics time per frame (ms)")
    ax.grid(axis="x", visible=False)
    titles(ax, "Locking the GPU clocks",
           "GPU float, spatial grid, median wall time of update(); locked = nvidia-smi --lock-gpu-clocks")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------------ summary --

def summary(rows, live, proto, xo, out):
    L = ["# Benchmark summary", "", "Generated by scripts/make_figures.py from results/.", ""]
    if rows:
        syn = [r for r in rows if r["input"] == "synthetic" and r["pacing"] == "tight"]
        ns = sorted({int(r["n"]) for r in syn})
        cols = [("python", "brute"), ("cpu_1", "brute"), ("cpu_all", "brute"), ("gpu", "brute"),
                ("cpu_1", "grid"), ("cpu_all", "grid"), ("gpu", "grid"), ("gpu_double", "grid")]
        L += ["## Synthetic sweep: analytics ms per frame (median)", "",
              "| vehicles | " + " | ".join(f"{IMPL[k][0]}, {p}" for k, p in cols) + " |",
              "|---:|" + "---:|" * len(cols)]
        for n in ns:
            cells = []
            for k, p in cols:
                m = [r for r in syn if r["n"] == n and r["key"] == k and r["pet"] == p]
                cells.append(f"{m[0]['total_ms_med']:.3g}" if m else "–")
            L.append(f"| {n:,} | " + " | ".join(cells) + " |")
        if xo:
            L += ["", f"GPU float faster than 20-thread C++ (grid) from about {xo:,.0f} vehicles."]
        L.append("")
        ev = {}
        for r in syn:
            ev.setdefault(int(r["n"]), set()).add((int(r["pet_events"]), int(r["ttc_events"])))
        bad = {n: e for n, e in ev.items() if len(e) > 1}
        L += ["Event counts (PET/TTC) identical across all configurations at: "
              + ", ".join(f"{n:,}" for n in ns if n not in bad) + "."]
        for n, e in bad.items():
            L.append(f"- {n:,} vehicles: counts differ across configurations: {sorted(e)} "
                     "(float vs double at the thresholds)")
        real = [r for r in rows if r["input"] == "real"]
        if real:
            L += ["", "## Real video (4_min.mp4): analytics ms per frame", "", "| backend | threads | pacing | "
                  "median | p90 | PET events | TTC events |", "|---|---:|---|---:|---:|---:|---:|"]
            for r in sorted(real, key=lambda r: r["total_ms_med"]):
                L.append(f"| {r['backend']} | {r['threads']} | {r['pacing']} | {r['total_ms_med']:.3f} | "
                         f"{r['total_ms_p90']:.3f} | {int(r['pet_events'])} | {int(r['ttc_events'])} |")
    if live:
        L += ["", "## Live pipeline (ms per frame, median)", "",
              "| analytics | imgsz | decode | YOLO + tracker | analytics | drawing | frame | fps |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for (b, s), a in sorted(live.items()):
            m = {c: np.median(a[c]) for c in ("decode_ms", "detect_ms", "analytics_ms", "draw_ms", "frame_ms")}
            L.append(f"| {b} | {s} | {m['decode_ms']:.1f} | {m['detect_ms']:.1f} | {m['analytics_ms']:.2f} | "
                     f"{m['draw_ms']:.1f} | {m['frame_ms']:.1f} | {1000 / m['frame_ms']:.0f} |")
    if proto is not None:
        n = len(proto)
        first = proto[: min(30, n)]
        last = proto[-min(30, n):]
        L += ["", "## Original prototype (pet_conflict_dashboard.py, headless)", "",
              f"{n} frames ({n / 30:.1f} s of video) timed.", "",
              "| | frame ms (median) | YOLO + tracker ms | stored tracks |", "|---|---:|---:|---:|",
              f"| first 30 frames | {np.median(first['frame_ms']):.0f} | {np.median(first['detect_ms']):.1f} | "
              f"{int(np.median(first['stored_tracks']))} |",
              f"| last 30 frames | {np.median(last['frame_ms']):.0f} | {np.median(last['detect_ms']):.1f} | "
              f"{int(np.median(last['stored_tracks']))} |"]
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    style()
    sweep = os.path.join(a.results, "sweep.csv")
    rows = load_sweep(sweep) if os.path.exists(sweep) else []
    xo = None
    if rows:
        xo = fig_scaling(rows, os.path.join(a.out, "fig1_scaling.png"))
        fig_speedup(rows, os.path.join(a.out, "fig2_speedup.png"))
        fig_stages(rows, os.path.join(a.out, "fig3_stages.png"))
        fig_algorithm(rows, os.path.join(a.out, "fig4_algorithm_vs_hardware.png"))
        fig_pacing(rows, os.path.join(a.out, "fig5_gpu_pacing.png"))
        fig_real_backends(rows, os.path.join(a.out, "fig6_real_video_backends.png"))
        lp = os.path.join(a.results, "sweep_locked.csv")
        if os.path.exists(lp):
            fig_locked(rows, load_sweep(lp), os.path.join(a.out, "fig9_locked_clocks.png"))
    live = load_live(a.results)
    fig_pipeline(live, os.path.join(a.out, "fig7_live_pipeline.png"))
    pp = os.path.join(a.results, "prototype_frames.csv")
    proto = np.genfromtxt(pp, delimiter=",", names=True) if os.path.exists(pp) else None
    fig_before_after(proto, live, os.path.join(a.out, "fig8_before_after.png"))
    summary(rows, live, proto, xo, os.path.join(a.out, "summary.md"))
    print("figures ->", a.out)


if __name__ == "__main__":
    main()
