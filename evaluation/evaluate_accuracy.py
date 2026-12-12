"""
evaluate_accuracy.py - metric error of every run against the tape measurements.

For each run and each feature picked with pick_image_points.py:
  1. every picked view of an end point whose image is registered in the run gives a
     viewing ray (the run's own camera pose and calibration);
  2. the rays are intersected in least squares (needs >= 2 views; the RMS distance
     of the point to the rays is reported as a quality check);
  3. the feature's model length is the distance between its two end points.
The feature with role 'scale' fixes the scale s = tape length / model length; all
'validation' features are then compared with the tape:
    absolute error = |s * model length - tape length|,  relative error = abs / tape.
Tape length is the mean of measured_m, repeat_1_m and repeat_2_m; their range is
reported as the tape spread.

Usage:
    python evaluate_accuracy.py --runs <runs folder> --picks image_picks.csv
        --measurements measurements.csv --out <results folder>

Writes:
    accuracy_features.csv   one row per run and validation feature
    accuracy_runs.csv       one row per run: scale (metres per model unit), median
                            and max errors, number of features evaluated
evaluate_clouds.py and evaluate_poses.py read the scale from accuracy_runs.csv.
"""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from sfm_common import find_runs, read_run_cameras, run_id, triangulate_rays


def tape_lengths(measurements):
    out = {}
    with open(measurements, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            vals = []
            for k in ("measured_m", "repeat_1_m", "repeat_2_m"):
                v = (row.get(k) or "").strip()
                if v:
                    vals.append(float(v))
            key = (row["building"].strip(), row["feature_id"].strip())
            out[key] = {"role": (row.get("role") or "").strip().lower(),
                        "description": row["description"].strip(),
                        "tape_m": float(np.mean(vals)) if vals else None,
                        "spread_cm": 100.0 * (max(vals) - min(vals)) if len(vals) > 1 else None,
                        "n_tape": len(vals)}
    return out


def load_picks(path):
    picks = defaultdict(list)  # (structure, feature, endpoint) -> [(image, x, y)]
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            picks[(r["structure"], r["feature_id"], r["endpoint"])].append((r["image"], float(r["x"]), float(r["y"])))
    return picks


def triangulate(cams, views, min_angle_deg):
    used = [(img, x, y) for img, x, y in views if img in cams]
    if len(used) < 2:
        return None, len(used), None, None
    centers = [cams[img].center for img, _, _ in used]
    dirs = [cams[img].ray_world(x, y) for img, x, y in used]
    # largest angle between any two rays: a tiny angle means an unreliable depth
    best = 0.0
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            c = float(np.clip(dirs[i] @ dirs[j], -1, 1))
            best = max(best, math.degrees(math.acos(c)))
    if best < min_angle_deg:
        return None, len(used), None, best
    X, rms = triangulate_rays(centers, dirs)
    return X, len(used), rms, best


def main():
    ap = argparse.ArgumentParser(description="Metric accuracy of every run from triangulated picks.")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--measurements", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-angle", type=float, default=2.0, help="minimum ray intersection angle in degrees")
    a = ap.parse_args()

    tape = tape_lengths(a.measurements)
    picks = load_picks(a.picks)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = find_runs(a.runs)
    if not runs:
        sys.exit(f"No runs under {a.runs}")

    feat_rows, run_rows = [], []
    for run in runs:
        info = run["info"]
        structure = info["structure"]
        rid = run_id(run, a.runs)
        base = {"run": rid, "structure": structure, "set_label": info["set_label"], "tool": info["tool"],
                "frontend": info["frontend"], "masks": info.get("masks", False), "repeat": info.get("repeat", 0)}
        features = sorted({f for (s, f, _) in picks if s == structure})
        if not features:
            continue
        cams = read_run_cameras(run["path"])
        lengths, quality = {}, {}
        for fid in features:
            pa, na, rmsa, anga = triangulate(cams, picks.get((structure, fid, "A"), []), a.min_angle)
            pb, nb, rmsb, angb = triangulate(cams, picks.get((structure, fid, "B"), []), a.min_angle)
            quality[fid] = (na, nb, rmsa, rmsb, anga, angb)
            if pa is not None and pb is not None:
                lengths[fid] = float(np.linalg.norm(pa - pb))

        scale_ids = [f for f in features if tape.get((structure, f), {}).get("role") == "scale"]
        scale, scale_feature, note = None, None, ""
        for f in scale_ids:
            if f in lengths and tape[(structure, f)]["tape_m"] and lengths[f] > 0:
                scale, scale_feature = tape[(structure, f)]["tape_m"] / lengths[f], f
                break
        if scale is None:
            note = "scale feature not triangulated (fewer than 2 registered views or too small an angle)" \
                if scale_ids else "no feature with role 'scale' for this structure"

        errs = []
        for fid in features:
            t = tape.get((structure, fid))
            if t is None or t["role"] != "validation":
                continue
            na, nb, rmsa, rmsb, anga, angb = quality[fid]
            row = dict(base, feature_id=fid, description=t["description"], tape_m=t["tape_m"],
                       tape_spread_cm=t["spread_cm"], views_a=na, views_b=nb,
                       ray_rms_a=rmsa, ray_rms_b=rmsb, angle_a_deg=anga, angle_b_deg=angb,
                       model_m=None, abs_err_cm=None, rel_err_pct=None)
            if scale is not None and fid in lengths and t["tape_m"]:
                model_m = scale * lengths[fid]
                row.update(model_m=model_m, abs_err_cm=100 * abs(model_m - t["tape_m"]),
                           rel_err_pct=100 * abs(model_m - t["tape_m"]) / t["tape_m"])
                # ray RMS is in model units; convert to cm for reading
                row.update(ray_rms_a=None if rmsa is None else 100 * scale * rmsa,
                           ray_rms_b=None if rmsb is None else 100 * scale * rmsb)
                errs.append((row["abs_err_cm"], row["rel_err_pct"]))
            feat_rows.append(row)

        run_rows.append(dict(base, scale_m_per_unit=scale, scale_feature=scale_feature,
                             n_validation=len(errs),
                             median_abs_err_cm=float(np.median([e[0] for e in errs])) if errs else None,
                             max_abs_err_cm=float(np.max([e[0] for e in errs])) if errs else None,
                             median_rel_err_pct=float(np.median([e[1] for e in errs])) if errs else None,
                             note=note))
        print(f"{rid}: scale {scale if scale is None else round(scale, 5)}, {len(errs)} validation features"
              + (f", median error {np.median([e[0] for e in errs]):.1f} cm" if errs else "")
              + (f" ({note})" if note else ""))

    def write(path, rows):
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {path}")

    write(out / "accuracy_features.csv", feat_rows)
    write(out / "accuracy_runs.csv", run_rows)


if __name__ == "__main__":
    main()
