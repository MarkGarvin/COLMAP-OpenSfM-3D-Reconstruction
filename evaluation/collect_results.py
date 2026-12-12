"""
collect_results.py - gather every run's numbers into one table.

Reads run_info.json and metrics.json of every run under --runs, and joins, when
they exist in --out:
    accuracy_runs.csv   (evaluate_accuracy.py)
    poses_eval.csv      (evaluate_poses.py)
    clouds_eval.csv     (evaluate_clouds.py)
and the achieved overlap from <datasets>/overlap_summary.csv (measure_overlap.py).

Usage:
    python collect_results.py --runs <runs folder> --out <results folder> [--datasets <datasets folder>]

Writes:
    results.csv          one row per run
    results_summary.csv  mean and standard deviation over repeats, one row per
                         structure x set x configuration (what the report tables use)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from sfm_common import find_runs, run_id

NUMERIC_SUMMARY = [
    "achieved_overlap", "registration_rate", "n_models", "share_in_largest", "sparse_points",
    "mean_track_length", "reprojection_error_px_mean", "dense_points", "total_time_s",
    "median_abs_err_cm", "median_rel_err_pct", "pos_rmse", "rot_median_deg",
    "voxels", "precision_0.02", "recall_0.02", "fscore_0.02", "precision_0.05", "recall_0.05",
    "fscore_0.05", "c2c_median_m", "plane_rms_m",
]


def read_csv(path, key="run"):
    if not path or not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def to_float(v):
    if v in (None, "", "None"):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def config_name(info):
    return f"{info['tool']}:{info['frontend']}" + ("+masks" if info.get("masks") else "") + \
        (":global" if info.get("mapper") == "global" else "")


def main():
    ap = argparse.ArgumentParser(description="Collect all run metrics into results.csv.")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default=None, help="folder with overlap_summary.csv")
    a = ap.parse_args()

    runs = find_runs(a.runs)
    if not runs:
        sys.exit(f"No runs under {a.runs}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    acc = read_csv(out / "accuracy_runs.csv")
    poses = read_csv(out / "poses_eval.csv")
    clouds = read_csv(out / "clouds_eval.csv")
    overlap = {}
    if a.datasets and (Path(a.datasets) / "overlap_summary.csv").exists():
        with open(Path(a.datasets) / "overlap_summary.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                overlap[(r["structure"], r["set_label"])] = r

    rows = []
    for run in runs:
        info, m = run["info"], run["metrics"]
        rid = run_id(run, a.runs)
        status = info.get("status", "ok")
        ov = overlap.get((info["structure"], info["set_label"]), {})
        row = {
            "run": rid, "structure": info["structure"], "set_label": info["set_label"],
            "config": config_name(info), "tool": info["tool"], "frontend": info["frontend"],
            "masks": bool(info.get("masks")), "mapper": info.get("mapper", "incremental"),
            "repeat": info.get("repeat", 0), "status": status,
            "n_images": m.get("n_input", len(info.get("images", []))),
            "achieved_overlap": to_float(ov.get("overlap_median")),
            "registered": m.get("registered", 0 if status == "no_model" else None),
            "registration_rate": m.get("registration_rate", 0.0 if status == "no_model" else None),
            "n_models": m.get("n_models"),
            "share_in_largest": m.get("share_in_largest"),
            "sparse_points": m.get("sparse_points"),
            "observations": m.get("observations"),
            "mean_track_length": m.get("mean_track_length"),
            "reprojection_error_px_mean": m.get("reprojection_error_px_mean"),
            "dense_points": m.get("dense_points"),
            "total_time_s": m.get("total_time_s"),
        }
        for k in ("scale_m_per_unit", "median_abs_err_cm", "max_abs_err_cm", "median_rel_err_pct", "n_validation"):
            row[k] = to_float(acc.get(rid, {}).get(k))
        p = poses.get(rid, {})
        row["pose_n_common"] = to_float(p.get("n_common"))
        row["pose_unit"] = p.get("unit")
        for k in ("pos_rmse", "pos_median", "rot_median_deg"):
            row[k] = to_float(p.get(k))
        c = clouds.get(rid, {})
        for k in ("voxels", "icp_fitness", "c2c_median_m", "c2c_p90_m", "plane_rms_m"):
            row[k] = to_float(c.get(k))
        for k in c:
            if k.startswith(("precision_", "recall_", "fscore_")):
                row[k] = to_float(c[k])
        rows.append(row)

    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out / 'results.csv'} ({len(rows)} runs)")

    groups = {}
    for r in rows:
        groups.setdefault((r["structure"], r["set_label"], r["config"]), []).append(r)
    summary = []
    for (structure, set_label, config), rs in sorted(groups.items()):
        s = {"structure": structure, "set_label": set_label, "config": config, "n_runs": len(rs),
             "n_no_model": sum(1 for r in rs if r["status"] == "no_model"),
             "n_images": rs[0]["n_images"]}
        for k in NUMERIC_SUMMARY:
            vals = [to_float(r.get(k)) for r in rs]
            vals = [v for v in vals if v is not None]
            s[f"{k}_mean"] = float(np.mean(vals)) if vals else None
            s[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        summary.append(s)
    with open(out / "results_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"Wrote {out / 'results_summary.csv'} ({len(summary)} groups)")


if __name__ == "__main__":
    main()
