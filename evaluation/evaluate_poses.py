"""
evaluate_poses.py - how far each run's camera poses are from a reference run.

Subsampled sets share photos with the densest set, so the same image has a pose
in every run. Each run's camera centres are aligned to the reference run's by a
similarity transform (Umeyama inside RANSAC), then per common image:
    position error = distance between aligned and reference camera centre
    rotation error = angle between aligned and reference camera orientation
Errors are in metres when the reference run has a scale in accuracy_runs.csv
(from evaluate_accuracy.py), otherwise in reference model units.

The reference is usually the densest set processed by COLMAP with SIFT; it is not
ground truth, so report these numbers as agreement with the reference.

Usage:
    python evaluate_poses.py --runs <runs folder> --out <results folder>
        [--reference colmap:sift --reference-set k1 --accuracy <results>/accuracy_runs.csv]

Writes poses_eval.csv, one row per run.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from sfm_common import (align_to_reference, find_runs, load_scales, pick_reference, read_run_cameras,
                        rotation_angle_deg, run_id)


def main():
    ap = argparse.ArgumentParser(description="Camera pose agreement with a reference run.")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="colmap:sift", help="tool:frontend[+masks] of the reference run")
    ap.add_argument("--reference-set", default="k1")
    ap.add_argument("--accuracy", default=None, help="accuracy_runs.csv for metric units")
    a = ap.parse_args()

    runs = find_runs(a.runs)
    if not runs:
        sys.exit(f"No runs under {a.runs}")
    scales = load_scales(a.accuracy or Path(a.out) / "accuracy_runs.csv")
    rows = []
    for structure in sorted({r["info"]["structure"] for r in runs}):
        ref = pick_reference(runs, structure, a.reference, a.reference_set)
        if ref is None:
            print(f"{structure}: no reference run {a.reference} on set {a.reference_set}; skipped")
            continue
        ref_id = run_id(ref, a.runs)
        cams_ref = read_run_cameras(ref["path"])
        unit_scale = scales.get(ref_id)
        unit = "m" if unit_scale else "model units"
        print(f"{structure}: reference {ref_id} ({len(cams_ref)} cameras, errors in {unit})")
        for run in runs:
            info = run["info"]
            if info["structure"] != structure:
                continue
            rid = run_id(run, a.runs)
            row = {"run": rid, "structure": structure, "set_label": info["set_label"], "tool": info["tool"],
                   "frontend": info["frontend"], "masks": info.get("masks", False), "repeat": info.get("repeat", 0),
                   "reference": ref_id, "unit": unit, "n_common": 0, "n_inliers": 0,
                   "pos_rmse": None, "pos_median": None, "pos_max": None,
                   "rot_mean_deg": None, "rot_median_deg": None, "rot_max_deg": None}
            if rid == ref_id:
                continue
            cams = read_run_cameras(run["path"])
            al = align_to_reference(cams, cams_ref)
            if al is None:
                rows.append(row)
                continue
            k = unit_scale or 1.0
            pos, rot = [], []
            for n in al["common"]:
                c = al["s"] * al["R"] @ cams[n].center + al["t"]
                pos.append(k * np.linalg.norm(c - cams_ref[n].center))
                R_aligned = cams[n].R @ al["R"].T  # world(ref) -> camera
                rot.append(rotation_angle_deg(R_aligned, cams_ref[n].R))
            pos, rot = np.array(pos), np.array(rot)
            row.update(n_common=len(al["common"]), n_inliers=int(al["inliers"].sum()),
                       pos_rmse=float(np.sqrt((pos ** 2).mean())), pos_median=float(np.median(pos)),
                       pos_max=float(pos.max()), rot_mean_deg=float(rot.mean()),
                       rot_median_deg=float(np.median(rot)), rot_max_deg=float(rot.max()))
            rows.append(row)
            print(f"  {rid}: {len(pos)} common cameras, position RMSE {row['pos_rmse']:.4f} {unit}, "
                  f"rotation median {row['rot_median_deg']:.3f} deg")

    if not rows:
        sys.exit("Nothing evaluated.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "poses_eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out / 'poses_eval.csv'}")


if __name__ == "__main__":
    main()
