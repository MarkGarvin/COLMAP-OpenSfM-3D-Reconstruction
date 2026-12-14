"""
relative_scale.py - a unit for evaluate_poses.py / evaluate_clouds.py when no
tape measurements exist.

SfM models have no real-world scale, so each building's model is in its own
arbitrary unit and errors cannot be compared between buildings. This script
gives every structure a common *relative* unit instead of metres:

    span   = largest distance between any two camera centres of the reference run
    1 unit = span / 10   (so the camera path is 10 units long in every building)

For each structure it writes one row for the reference run (default: COLMAP,
SIFT, 80pct set) to a CSV in the same format as evaluate_accuracy.py's
accuracy_runs.csv, so it can be passed to the other scripts with --accuracy.
Everything those scripts then label "m" is in these units: multiply a value
by 10 to get "% of the camera-path span". With the scripts' defaults
(voxel 0.01, taus 0.02 and 0.05) the voxel is 0.1 % of the span and the
thresholds are 0.2 % and 0.5 % of the span.

Usage:
    python evaluation\\relative_scale.py --runs <runs folder> --out results\\relative_scale.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sfm_common import find_runs, pick_reference, read_run_cameras, run_id  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Relative unit (camera-path span) per structure.")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="colmap:sift")
    ap.add_argument("--reference-set", default="80pct")
    ap.add_argument("--units-per-span", type=float, default=10.0)
    a = ap.parse_args()

    runs = find_runs(a.runs)
    if not runs:
        sys.exit(f"No runs under {a.runs}")
    rows = []
    for structure in sorted({r["info"]["structure"] for r in runs}):
        ref = pick_reference(runs, structure, a.reference, a.reference_set)
        if ref is None:
            print(f"{structure}: no reference run ({a.reference}, {a.reference_set}) - skipped")
            continue
        cams = read_run_cameras(ref["path"])
        if len(cams) < 2:
            print(f"{structure}: reference has fewer than 2 cameras - skipped")
            continue
        c = np.array([cam.center for cam in cams.values()])
        span = float(max(np.linalg.norm(c - p, axis=1).max() for p in c))
        rows.append({"run": run_id(ref, a.runs), "structure": structure,
                     "scale_m_per_unit": a.units_per_span / span, "span_model_units": span,
                     "n_cameras": len(cams), "unit": f"1/{a.units_per_span:g} of camera-path span"})
        print(f"{structure}: reference {run_id(ref, a.runs)}, {len(cams)} cameras, "
              f"path span {span:.4f} model units -> 1 unit = 1/{a.units_per_span:g} of the span")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "structure", "scale_m_per_unit", "span_model_units",
                                          "n_cameras", "unit"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out} ({len(rows)} structures)")


if __name__ == "__main__":
    main()
