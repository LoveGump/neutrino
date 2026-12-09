"""Comparison charts for the reproduction slides.

Every "ours" number is parsed from raw analysis output under artifact/dynamic/
(logs/*.txt produced by the repro_scripts, csv, and trace .bin files) - nothing is
typed in by hand. "paper" numbers are transcribed from paper/paper.pdf and each one
is listed in PAPER_* below with its source location so it can be checked.

Run from artifact/:  python ppt/make_charts.py
Output: ppt/build/charts/*.png
"""
import csv
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ART = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DYN = os.path.join(ART, "dynamic")
OUT = os.path.join(ART, "ppt", "build", "charts")
os.makedirs(OUT, exist_ok=True)

# palette: reference categorical slots 1-3, validated with dataviz validate_palette.js
C_OURS, C_PAPER, C_NCU = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})

# ---------------- paper values (transcribed, with source) ----------------
# §4.6, paper.pdf p.10: "No.block:32768 Exec:680869 Sched:142674"; kernel times in ns
PAPER_E1_SCHED = (680869, 142674)
PAPER_E1_TIME = {"torch.zeros": 34493, "cuMemsetD16": 24630, "persistent": 24891}
# Table 3, paper.pdf p.12 (slowdown)
PAPER_T3 = {
    "gemm":         (0.9997, 0.9873, 0.9868, 8.8933),
    "gemm-streamk": (1.0050, 1.0034, 1.0022, 10.3709),
    "conv":         (1.0327, 1.1061, 1.0934, 2.7463),
    "gmm":          (0.9804, 0.9796, 0.9798, 8.3589),
    "attn":         (0.9999, 1.0256, 1.0257, 2.9392),
    "norm":         (1.0251, 1.0981, 1.0951, 5.4392),
    "softmax":      (1.0004, 1.0006, 1.0006, 13.1630),
    "sum":          (1.0653, 1.0390, 1.0389, 4.4597),
    "pool":         (1.0406, 1.3875, 1.3882, 7.2559),
    "embedding":    (1.0068, 0.9995, 1.0009, 9.1155),
    "gather":       (0.9596, 0.9782, 0.9957, 5.5659),
}  # order: block_sched, tensorop_count, gmem_bytes, dmat
# Fig.12, paper.pdf p.13 bar labels (bytes, as printed)
PAPER_F12 = {
    "resnet-bs32": ("6.1MB", "98MB", "7.08GB"), "sd-bs1": ("3.1MB", "50MB", "1.78GB"),
    "mamba-bs32": ("5.5MB", "88MB", "2.45GB"), "llama1b-bs32": ("224KB", "3.5MB", "759MB"),
    "llama3b-bs32": ("384KB", "6MB", "1.05GB"), "llama8b-bs32": ("512KB", "8MB", "1.35GB"),
    "llama8b-bs128": ("2MB", "32MB", "2.75GB"), "llama8b-bs256": ("4MB", "64MB", "5.50GB"),
}
# Fig.13, paper.pdf p.13 bar labels (x of original), order thr_sched, tensor_count, gmem_bytes.
# Read off the 500-dpi crop of the vector figure. Paper GEMM is M/N/K=4096 -> compare with our gemm4096.
PAPER_F13_NEU = {"attn": (1.39, 2.38, 2.56), "gmm": (1.36, 1.38, 1.42),
                 "conv": (1.36, 5.45, 5.32), "gemm4096": (1.56, 2.97, 2.98)}
PAPER_F13_NCU = {"attn": (2.31, 5.69, 4.76), "gmm": (3.47, 13.10, 7.97),
                 "conv": (4.17, 15.38, 9.03), "gemm4096": (7.34, 15.47, 18.22)}


def read(path):
    return open(os.path.join(DYN, path), errors="ignore").read()


def to_bytes(s):
    m = re.match(r"([\d.]+)(GB|MB|KB|B)", s)
    return float(m.group(1)) * {"GB": 2**30, "MB": 2**20, "KB": 2**10, "B": 1}[m.group(2)]


def label_bars(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, color=INK)


# ---------------- E1 ----------------
def e1():
    runs = []
    for line in read("logs/e1_block_sched.txt").splitlines():
        m = re.search(r"Dec03_(\d+)_\d+/.*Running:(\d+) Scheduling:(\d+)", line)
        if m:
            runs.append((m.group(1), int(m.group(2)), int(m.group(3))))
    persist = [tuple(map(int, re.search(r"No.block:(\d+) Running:(\d+) Scheduling:(\d+)", l).groups()))
               for l in read("logs/e1_block_sched.txt").splitlines() if "persist" in l]
    prof = {}
    for line in read("logs/e1_block_sched_opt.txt").splitlines():
        m = re.match(r"\[profiler\] (.+?)\s+kernel median\s+(\d+) ns", line)
        if m:
            prof[m.group(1).split(" (")[0].strip()] = int(m.group(2))
    print("E1 runs", runs, "persist", persist, "profiler", prof)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    labels = ["paper"] + [f"run {i+1}" for i in range(len(runs))] + ["persistent\n(ours)"]
    run_v = [PAPER_E1_SCHED] + [(r[1], r[2]) for r in runs] + [(persist[0][1], persist[0][2])]
    pct = [s / (e + s) * 100 for e, s in run_v]
    colors = [C_PAPER] + [C_OURS] * len(runs) + [C_OURS]
    bars = ax.bar(range(len(pct)), pct, width=0.55, color=colors)
    label_bars(ax, bars, lambda v: f"{v:.1f}%")
    ax.set_xticks(range(len(pct)), labels, fontsize=9)
    ax.set_ylabel("scheduling share = Sched / (Exec + Sched)")
    ax.set_title("Block scheduling share, FillFunctor (32768 blocks)", fontsize=11, color=INK, loc="left")
    ax.set_ylim(0, max(pct) * 1.25)

    ax = axes[1]
    names = [("torch.zeros", "torch.zeros"), ("cuMemsetD16", "cuMemsetD16"),
             ("zero_init_persistent", "persistent")]
    x = range(len(names))
    w = 0.36
    ours = [prof[k] / 1000 for k, _ in names]
    paper = [PAPER_E1_TIME[p] / 1000 for _, p in names]
    b1 = ax.bar([i - w / 2 for i in x], paper, w, color=C_PAPER, label="paper (RTX 3080)")
    b2 = ax.bar([i + w / 2 for i in x], ours, w, color=C_OURS, label="ours (A100)")
    label_bars(ax, b1, lambda v: f"{v:.1f}")
    label_bars(ax, b2, lambda v: f"{v:.1f}")
    ax.set_xticks(list(x), [p for _, p in names])
    ax.set_ylabel("kernel time (µs, median of 500)")
    ax.set_title("Zero-fill 4096x4096 fp16: kernel time", fontsize=11, color=INK, loc="left")
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(paper + ours) * 1.25)
    fig.savefig(os.path.join(OUT, "e1.png"))
    plt.close(fig)


# ---------------- E3 ----------------
def e3():
    ours = {}
    for line in read("logs/e3_overhead_filtered.txt").splitlines():
        w, p, s, r = line.split()
        ours[(w, p)] = (float(s), float(r))
    # Triton: target kernel only (see results.md E3), parsed from per-kernel breakdown
    cur = None
    for line in read("logs/e3_overhead_by_kernel.txt").splitlines():
        if line.endswith("/trace"):
            cur = line.split("/")[:2]
        else:
            m = re.search(r"mean=([\d.]+)\s+median=[\d.]+\s+(\S+)$", line)
            if m and cur and cur[0] in ("attn", "gmm") and m.group(2) in ("_attn_fwd", "gmm"):
                ours[(cur[0], cur[1])] = (float(m.group(1)), ours[(cur[0], cur[1])][1])
    print("E3", {k: round(v[0], 3) for k, v in ours.items()})
    wl = list(PAPER_T3)
    probes = ["block_sched", "tensorop_count", "gmem_bytes", "dmat"]
    titles = ["block_sched", "tensorop_count", "gmem_bytes"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True)
    for k, ax in enumerate(axes):
        y = range(len(wl))
        pv = [PAPER_T3[w][k] for w in wl]
        ov = [ours[(w, probes[k])][0] for w in wl]
        ax.axvline(1.0, color=AXIS, lw=1)
        ax.scatter(pv, y, s=36, color=C_PAPER, label="paper", zorder=3)
        ax.scatter(ov, y, s=36, color=C_OURS, label="ours", zorder=3, marker="D")
        ax.set_yticks(list(y), wl)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.set_title(titles[k], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("kernel slowdown (x)")
        mean_p, mean_o = sum(pv) / len(pv), sum(ov) / len(ov)
        ax.text(0.98, 0.02, f"mean paper {mean_p:.3f}\nmean ours  {mean_o:.3f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9, color=INK2, family="DejaVu Sans Mono")
    axes[0].legend(loc="upper right")
    fig.savefig(os.path.join(OUT, "e3_light.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.0))
    x = range(len(wl))
    w = 0.38
    pv = [PAPER_T3[k][3] for k in wl]
    ov = [ours[(k, "dmat")][0] for k in wl]
    b1 = ax.bar([i - w / 2 for i in x], pv, w, color=C_PAPER, label=f"paper (mean {sum(pv)/len(pv):.2f}x)")
    b2 = ax.bar([i + w / 2 for i in x], ov, w, color=C_OURS, label=f"ours (mean {sum(ov)/len(ov):.2f}x)")
    label_bars(ax, b1, lambda v: f"{v:.1f}")
    label_bars(ax, b2, lambda v: f"{v:.1f}")
    ax.set_xticks(list(x), wl, rotation=20)
    ax.set_ylabel("kernel slowdown (x)")
    ax.set_title("dmat probe: kernel slowdown", fontsize=11, color=INK, loc="left")
    ax.legend(loc="upper left")
    fig.savefig(os.path.join(OUT, "e3_dmat.png"))
    plt.close(fig)
    return ours


# ---------------- E4 ----------------
def e4():
    ours = {}
    for line in read("logs/e4_compare_max_mem.txt").splitlines():
        m = re.match(r"(\S+)\s+(\S+)\s+orig\s+(\S+).*probe\s+(\S+)", line)
        ours[(m.group(1), m.group(2))] = (to_bytes(m.group(3)), to_bytes(m.group(4)))
    models = list(PAPER_F12)
    cols = [("block_sched", 0), ("gmem_bytes", 1), ("dmat", 2)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (p, k) in zip(axes, cols):
        x = range(len(models))
        pv = [to_bytes(PAPER_F12[m][k]) for m in models]
        ov = [ours[(m, p)][1] for m in models]
        ax.bar([i - 0.2 for i in x], pv, 0.38, color=C_PAPER, label="paper")
        ax.bar([i + 0.2 for i in x], ov, 0.38, color=C_OURS, label="ours")
        ax.set_yscale("log", base=2)
        ax.set_xticks(list(x), [m.replace("llama", "L").replace("resnet", "res").replace("mamba", "mam").replace("-bs", "\nbs") for m in models], fontsize=8)
        lo, hi = min(pv + ov) / 4, max(pv + ov) * 4
        ax.set_ylim(lo, hi)
        ticks = [2**e for e in range(int(__import__("math").log2(lo)) + 1, int(__import__("math").log2(hi)) + 1, 2)]
        ax.set_yticks(ticks, [f"{t/2**10:.0f}KB" if t < 2**20 else f"{t/2**20:.3g}MB" if t < 2**30 else f"{t/2**30:.3g}GB" for t in ticks])
        ax.set_title(f"{p}" + ("  (= tensorop_count)" if p == "gmem_bytes" else ""), fontsize=11, color=INK, loc="left")
    axes[0].set_ylabel("max probe memory (log scale)")
    axes[0].legend(loc="upper left", ncol=2)
    fig.savefig(os.path.join(OUT, "e4.png"))
    plt.close(fig)
    match = sum(1 for m in models for p, k in cols + [("tensorop_count", 1)]
                if abs(ours[(m, p)][1] - to_bytes(PAPER_F12[m][k])) / to_bytes(PAPER_F12[m][k]) < 0.02)
    print("E4 matches within 2%:", match, "/ 32")
    return ours, match


# ---------------- E5 ----------------
def e5():
    rows = {}
    for n in ("attn", "gmm", "conv", "gemm", "gemm4096"):
        rows[n] = list(csv.DictReader(open(os.path.join(DYN, "exposed_latency", "run_tmp", f"{n}_dynamic.csv"))))
    print("E5", {n: [round(float(r["neutrino"]) / float(r["original"]), 2) for r in rs] for n, rs in rows.items()})
    probes = ["thr_sched", "tensor_count", "gmem_bytes"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.0))
    for ax, n in zip(axes, ("attn", "gmm", "conv", "gemm4096")):
        x = range(3)
        w = 0.26
        ours = [float(r["neutrino"]) / float(r["original"]) for r in rows[n]]
        b1 = ax.bar([i - w for i in x], PAPER_F13_NCU[n], w, color=C_NCU, label="paper NCU")
        b2 = ax.bar(list(x), PAPER_F13_NEU[n], w, color=C_PAPER, label="paper Neutrino")
        b3 = ax.bar([i + w for i in x], ours, w, color=C_OURS, label="ours Neutrino")
        for bs in (b1, b2, b3):
            for b in bs:
                ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                            xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                            fontsize=7.5, color=INK)
        ax.set_xticks(list(x), ["thr", "tensor", "gmem"])
        ax.set_title(f"{n}  (orig {float(rows[n][0]['original']):.2f} ms)", fontsize=11, color=INK, loc="left")
        ax.set_ylim(0, max(PAPER_F13_NCU[n] + tuple(ours)) * 1.2)
    axes[0].set_ylabel("exposed latency / original (x)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.savefig(os.path.join(OUT, "e5.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = range(3)
    w = 0.36
    for k, (n, c) in enumerate((("gemm", C_PAPER), ("gemm4096", C_OURS))):
        tot = [float(r["neutrino"]) / float(r["original"]) for r in rows[n]]
        b = ax.bar([i + (k - 0.5) * w for i in x], tot, w, color=c,
                   label=f"{n} (orig {float(rows[n][0]['original']):.3f} ms)")
        label_bars(ax, b, lambda v: f"{v:.1f}")
    ax.set_xticks(list(x), probes)
    ax.set_ylabel("exposed latency / original (x)")
    ax.set_title("Same probes, larger GEMM (ours)", fontsize=11, color=INK, loc="left")
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(OUT, "e5_gemm.png"))
    plt.close(fig)
    return rows


if __name__ == "__main__":
    e1()
    e3()
    e4()
    e5()
    print("charts in", OUT)
