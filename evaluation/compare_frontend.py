"""
compare_frontend.py - baseline vs masked front end, side by side.

Reads results.csv (collect_results.py) and pairs every masked run with the
baseline run of the same structure, set and pipeline (same features, no masks).
Writes, into <results>/:
    frontend_comparison.csv          one row per structure x pipeline, baseline and masked columns + change
    figures/table_frontend.tex       booktabs rows for the report's Table "masked front end"
    figures/frontend_low.png / .pdf  grouped bars: baseline (solid) vs masked (hatched)

Lengths (pos_rmse, c2c, plane_rms) come out of evaluate_*.py in the units of
relative_scale.py (1 unit = 1/10 of the reference camera-path span); this
script reports them as "% of camera-path span" (x 100 / --units-per-span).

Usage:
    python evaluation\\compare_frontend.py --results results [--set 50pct]
"""
import argparse
import csv
import sys
from pathlib import Path


def f(v):
    try:
        return float(v) if v not in (None, "", "None") else None
    except ValueError:
        return None


METRICS = [
    # key, label, kind ("rate" -> %, "span" -> % of span, "deg", "num", "px"), higher_is_better
    ("registration_rate", "Registered images (%)", "rate", True),
    ("sparse_points", "Sparse points", "num", True),
    ("mean_track_length", "Mean track length", "num2", True),
    ("reprojection_error_px_mean", "Reprojection error (px)", "px", False),
    ("dense_points", "Dense points", "num", True),
    ("pos_rmse", "Camera position RMSE (% span)", "span", False),
    ("rot_median_deg", "Median rotation error (deg)", "deg", False),
    ("fscore_0.02", "F-score @0.2% span", "frac", True),
    ("plane_rms_m", "Plane RMS (% span)", "span", False),
]


def main():
    ap = argparse.ArgumentParser(description="Baseline vs masked front end.")
    ap.add_argument("--results", required=True, help="folder with results.csv")
    ap.add_argument("--set", default="50pct", help="set label the masked runs used")
    ap.add_argument("--units-per-span", type=float, default=10.0, help="as in relative_scale.py")
    a = ap.parse_args()

    res = Path(a.results)
    src = res / "results.csv"
    if not src.exists():
        sys.exit(f"{src} not found - run collect_results.py first")
    with open(src, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["set_label"] == a.set and r.get("status", "ok") == "ok"]

    span_factor = 100.0 / a.units_per_span
    base, masked = {}, {}
    for r in rows:
        key = (r["structure"], r["tool"], r["frontend"])
        (masked if r["masks"] in ("True", "true", "1") else base)[key] = r
    pairs = [(k, base[k], masked[k]) for k in sorted(masked) if k in base]
    if not pairs:
        sys.exit(f"No baseline/masked pairs on set {a.set} in {src}")

    def value(r, key, kind):
        v = f(r.get(key))
        if v is None:
            return None
        if kind == "rate":
            return 100.0 * v
        if kind == "span":
            return v * span_factor
        return v

    out_rows = []
    for (structure, tool, frontend), b, m in pairs:
        row = {"structure": structure, "pipeline": tool, "features": frontend, "set": a.set,
               "images": b.get("n_images"), "registered_base": b.get("registered"),
               "registered_masked": m.get("registered")}
        for key, _, kind, _ in METRICS:
            vb, vm = value(b, key, kind), value(m, key, kind)
            row[f"{key}_base"] = vb
            row[f"{key}_masked"] = vm
            row[f"{key}_change"] = (vm - vb) if (vb is not None and vm is not None) else None
        out_rows.append(row)

    with open(res / "frontend_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"Wrote {res / 'frontend_comparison.csv'} ({len(out_rows)} pairs)")

    # console summary
    for r in out_rows:
        print(f"\n{r['structure']} / {r['pipeline']} ({r['features']}), {r['set']}:")
        for key, label, kind, better in METRICS:
            vb, vm = r[f"{key}_base"], r[f"{key}_masked"]
            if vb is None and vm is None:
                continue
            fmt = (lambda v: "-" if v is None else (f"{v:,.0f}" if kind == "num" else f"{v:.3f}"))
            tag = ""
            if vb is not None and vm is not None and vb != vm:
                tag = "  better" if (vm > vb) == better else "  worse"
            print(f"  {label:<32} {fmt(vb):>12} -> {fmt(vm):>12}{tag}")

    figs = res / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # LaTeX rows
    def tex(v, kind):
        if v is None:
            return "--"
        if kind == "num":
            return f"{v:,.0f}".replace(",", "{,}")
        if kind in ("rate",):
            return f"{v:.0f}"
        if kind in ("deg", "px", "num2"):
            return f"{v:.2f}"
        return f"{v:.3f}"
    tex_metrics = [("registration_rate", "rate"), ("reprojection_error_px_mean", "px"),
                   ("sparse_points", "num"), ("rot_median_deg", "deg"),
                   ("fscore_0.02", "frac"), ("plane_rms_m", "span")]
    lines = ["% structure & pipeline & Reg. % (base / mask) & Reproj. px & Sparse pts & Rot. deg & F@0.2% & Plane RMS % span"]
    for r in out_rows:
        cells = [r["structure"].upper() if len(r["structure"]) <= 3 else r["structure"].capitalize(),
                 "COLMAP" if r["pipeline"] == "colmap" else "OpenSfM"]
        for key, kind in tex_metrics:
            cells.append(f"{tex(r[key + '_base'], kind)} / {tex(r[key + '_masked'], kind)}")
        lines.append(" & ".join(cells) + r" \\")
    (figs / "table_frontend.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {figs / 'table_frontend.tex'}")

    # figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - figure skipped")
        return
    panels = [(k, lab, kind) for k, lab, kind, _ in METRICS
              if k in ("registration_rate", "reprojection_error_px_mean", "rot_median_deg",
                       "fscore_0.02", "plane_rms_m")
              and any(r[f"{k}_base"] is not None or r[f"{k}_masked"] is not None for r in out_rows)]
    labels = [f"{r['structure'].upper() if len(r['structure']) <= 3 else r['structure'].capitalize()}\n"
              f"{'CM' if r['pipeline'] == 'colmap' else 'OS'}" for r in out_rows]
    colors = ["#257de0" if r["pipeline"] == "colmap" else "#f47230" for r in out_rows]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.0), squeeze=False)
    import numpy as np
    x = np.arange(len(out_rows))
    wdt = 0.38
    for ax, (key, lab, kind) in zip(axes[0], panels):
        vb = [r[f"{key}_base"] if r[f"{key}_base"] is not None else 0 for r in out_rows]
        vm = [r[f"{key}_masked"] if r[f"{key}_masked"] is not None else 0 for r in out_rows]
        ax.bar(x - wdt / 2, vb, wdt, color=colors, edgecolor="#1f1f1f", linewidth=0.6, label="baseline")
        ax.bar(x + wdt / 2, vm, wdt, color="white", edgecolor=colors, hatch="////", linewidth=1.0, label="+ masks")
        ax.set_title(lab, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", color="#e4e4e4", linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor="#257de0", label="COLMAP (CM)"),
                        Patch(facecolor="#f47230", label="OpenSfM (OS)"),
                        Patch(facecolor="#9a9a9a", edgecolor="#1f1f1f", label="baseline"),
                        Patch(facecolor="white", edgecolor="#6b6b6b", hatch="////", label="+ semantic masks")],
               loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(figs / f"frontend_low.{ext}", dpi=200)
    print(f"Wrote {figs / 'frontend_low.png'} / .pdf")


if __name__ == "__main__":
    main()
