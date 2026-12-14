"""
make_figures.py - report figures and a LaTeX table from results_summary.csv.

Usage:
    python make_figures.py --results <results folder> [--out <results>/figures]

Draws (each only if its numbers exist), one panel per structure, one line per
configuration with +-1 standard deviation over repeats:
    registration_vs_overlap   registration rate        (Q1)
    accuracy_vs_overlap       median absolute error    (Q2)
    fscore_vs_overlap         F-score at 2 cm          (Q3)
    pose_vs_overlap           camera position RMSE     (Q4/Q5)
    runtime                   mean total run time per configuration (Q6)
The x axis is the median achieved overlap from measure_overlap.py; without it,
the sets are placed in order k1, k2, ... (decreasing overlap).
Also writes table_sparse.tex (booktabs rows for the report's sparse-results table).

Colours follow the configuration, never its rank; COLMAP lines are solid and
OpenSfM lines dashed, and each front end has its own marker, so lines stay
distinguishable without colour.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

# Fixed configuration -> colour slot (validated categorical palette, light mode).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CONFIG_ORDER = ["colmap:sift", "opensfm:hahog", "colmap:aliked+masks", "opensfm:learned+masks",
                "colmap:aliked", "opensfm:learned", "opensfm:sift", "colmap:sift+masks"]
MARKERS = {"sift": "o", "hahog": "s", "aliked": "^", "learned": "D", "akaze": "v", "orb": "P"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def to_float(v):
    try:
        return float(v) if v not in (None, "", "None") else None
    except ValueError:
        return None


def set_rank(label):
    m = re.search(r"(\d+)", label)
    return int(m.group(1)) if m else 0


def color_for(config, extra):
    if config in CONFIG_ORDER:
        return PALETTE[CONFIG_ORDER.index(config) % len(PALETTE)]
    if config not in extra:
        extra.append(config)
    return PALETTE[(len(CONFIG_ORDER) + extra.index(config)) % len(PALETTE)]


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def line_figure(rows, metric, ylabel, fname, out, scale=1.0, ylim=None):
    import matplotlib.pyplot as plt

    have = [r for r in rows if to_float(r.get(f"{metric}_mean")) is not None]
    if not have:
        print(f"skip {fname}: no '{metric}' values")
        return
    structures = sorted({r["structure"] for r in have})
    use_overlap = all(to_float(r.get("achieved_overlap_mean")) is not None for r in have)
    fig, axes = plt.subplots(1, len(structures), figsize=(3.4 * len(structures) + 0.6, 2.8),
                             squeeze=False, sharey=True)
    extra = []
    handles = {}
    for ax, structure in zip(axes[0], structures):
        rs = [r for r in have if r["structure"] == structure]
        sets = sorted({r["set_label"] for r in rs}, key=set_rank)
        for config in sorted({r["config"] for r in rs},
                             key=lambda c: CONFIG_ORDER.index(c) if c in CONFIG_ORDER else 99):
            cr = sorted((r for r in rs if r["config"] == config), key=lambda r: set_rank(r["set_label"]))
            if use_overlap:
                x = [100 * to_float(r["achieved_overlap_mean"]) for r in cr]
            else:
                x = [sets.index(r["set_label"]) for r in cr]
            y = np.array([scale * to_float(r[f"{metric}_mean"]) for r in cr])
            e = np.array([scale * (to_float(r.get(f"{metric}_std")) or 0.0) for r in cr])
            tool, _, rest = config.partition(":")
            frontend = rest.split("+")[0]
            h = ax.errorbar(x, y, yerr=e, color=color_for(config, extra), linewidth=2,
                            linestyle="-" if tool == "colmap" else "--", marker=MARKERS.get(frontend, "o"),
                            markersize=5, markeredgecolor="white", markeredgewidth=0.8,
                            capsize=2.5, elinewidth=1)
            handles[config] = h
        ax.set_title(structure.replace("_", " "), fontsize=9, color=INK)
        if use_overlap:
            ax.set_xlabel("achieved overlap (%)", fontsize=8, color=INK2)
            ax.invert_xaxis()
        else:
            ax.set_xticks(range(len(sets)))
            ax.set_xticklabels(sets)
            ax.set_xlabel("set (every k-th image)", fontsize=8, color=INK2)
        if ylim:
            ax.set_ylim(*ylim)
        style(ax)
    axes[0][0].set_ylabel(ylabel, fontsize=8, color=INK2)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(4, len(handles)),
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12 if len(handles) <= 4 else 0.2, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{fname}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out / fname}.png/.pdf")


def runtime_figure(rows, out):
    import matplotlib.pyplot as plt

    vals = {}
    for r in rows:
        t = to_float(r.get("total_time_s_mean"))
        if t is not None:
            vals.setdefault(r["config"], []).append(t)
    if not vals:
        print("skip runtime: no times")
        return
    configs = sorted(vals, key=lambda c: CONFIG_ORDER.index(c) if c in CONFIG_ORDER else 99)
    means = [np.mean(vals[c]) / 60 for c in configs]
    extra = []
    fig, ax = plt.subplots(figsize=(5.5, 0.45 * len(configs) + 0.8))
    y = np.arange(len(configs))
    ax.barh(y, means, height=0.6, color=[color_for(c, extra) for c in configs], edgecolor="white", linewidth=2)
    for yi, m in zip(y, means):
        ax.text(m, yi, f"  {m:.1f} min", va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(configs, fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("mean total run time per set (min; COLMAP on GPU, OpenSfM on CPU)", fontsize=8, color=INK2)
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"runtime.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out / 'runtime'}.png/.pdf")


def latex_table(rows, out):
    def fmt(r, k, digits, scale=1.0):
        m, s = to_float(r.get(f"{k}_mean")), to_float(r.get(f"{k}_std"))
        if m is None:
            return "--"
        txt = f"{scale * m:.{digits}f}"
        return txt + (f" $\\pm$ {scale * s:.{digits}f}" if s is not None else "")

    lines = ["% Generated by make_figures.py: paste into the sparse-results table",
             "% Structure & Configuration & Set & Overlap & Reg. rate & Models & Points & Track len. & Reproj. err. (px)"]
    for r in sorted(rows, key=lambda r: (r["structure"], r["config"], set_rank(r["set_label"]))):
        ov = to_float(r.get("achieved_overlap_mean"))
        lines.append(" & ".join([
            r["structure"].replace("_", "\\_"), r["config"].replace("_", "\\_"), r["set_label"],
            f"{100 * ov:.0f}\\%" if ov is not None else "--",
            fmt(r, "registration_rate", 2), fmt(r, "n_models", 1), fmt(r, "sparse_points", 0),
            fmt(r, "mean_track_length", 2), fmt(r, "reprojection_error_px_mean", 2)]) + " \\\\")
    (out / "table_sparse.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out / 'table_sparse.tex'}")


def main():
    ap = argparse.ArgumentParser(description="Figures from results_summary.csv.")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")

    path = Path(a.results) / "results_summary.csv"
    if not path.exists():
        sys.exit(f"{path} not found. Run collect_results.py first.")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = Path(a.out) if a.out else Path(a.results) / "figures"
    out.mkdir(parents=True, exist_ok=True)

    line_figure(rows, "registration_rate", "registration rate (%)", "registration_vs_overlap", out,
                scale=100, ylim=(0, 105))
    line_figure(rows, "median_abs_err_cm", "median absolute error (cm)", "accuracy_vs_overlap", out)
    line_figure(rows, "fscore_0.02", "F-score at 2 cm", "fscore_vs_overlap", out, ylim=(0, 1.02))
    line_figure(rows, "pos_rmse", "camera position RMSE", "pose_vs_overlap", out)
    runtime_figure(rows, out)
    latex_table(rows, out)


if __name__ == "__main__":
    main()
