"""
evaluate_clouds.py - density, completeness, accuracy and noise of the dense clouds.

Every run's dense cloud is brought into the frame of a reference run (default:
the densest set with COLMAP + SIFT) using a similarity transform estimated from
common camera centres, optionally refined by ICP, and scaled to metres with the
reference's scale from evaluate_accuracy.py. Then, after voxel downsampling:

    voxels      occupied voxels (surface covered, independent of fusion density)
    precision   share of the run's points within tau of the reference cloud
    recall      share of the reference's points within tau of the run's cloud
    fscore      2 P R / (P + R)                      (Tanks and Temples style)
    c2c_*       run-to-reference distance statistics (median, mean, 90th percentile)
    plane_rms   RMS distance to the best RANSAC plane, averaged over the N largest
                planes: a noise measure that needs no reference

The reference is not ground truth: it favours the pipeline it came from. Run the
script a second time with --reference opensfm:hahog to report the other side.

Usage:
    python evaluate_clouds.py --runs <runs folder> --out <results folder>
        [--reference colmap:sift --reference-set k1 --voxel 0.01 --taus 0.02 0.05
         --accuracy <results>/accuracy_runs.csv --heatmaps]

Writes clouds_eval.csv (one row per run) and, with --heatmaps, heatmaps/<run>.ply
clouds coloured by distance to the reference (blue = 0, red >= the largest tau).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from sfm_common import (align_to_reference, find_runs, load_cloud, load_scales, pick_reference,
                        read_run_cameras, run_id, transform_cloud)


def dense_path(run):
    rel = run["info"].get("dense_cloud")
    if rel:
        return run["path"] / rel
    for cand in ("dense/fused.ply", "undistorted/depthmaps/merged.ply"):
        if (run["path"] / cand).exists():
            return run["path"] / cand
    return None


def crop_to(pcd, box):
    import open3d as o3d
    return pcd.crop(o3d.geometry.AxisAlignedBoundingBox(box[0], box[1]))


def plane_rms(pcd, threshold, n_planes=3, min_points=200):
    """Mean RMS point-to-plane distance of the n largest RANSAC planes."""
    rest = pcd
    values = []
    for _ in range(n_planes):
        if len(rest.points) < min_points:
            break
        model, inl = rest.segment_plane(distance_threshold=threshold, ransac_n=3, num_iterations=2000)
        if len(inl) < min_points:
            break
        pts = np.asarray(rest.points)[inl]
        n = np.asarray(model[:3])
        d = (pts @ n + model[3]) / np.linalg.norm(n)
        values.append(float(np.sqrt((d ** 2).mean())))
        rest = rest.select_by_index(inl, invert=True)
    return float(np.mean(values)) if values else None, len(values)


def main():
    ap = argparse.ArgumentParser(description="Dense cloud metrics against a reference run.")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="colmap:sift")
    ap.add_argument("--reference-set", default="k1")
    ap.add_argument("--accuracy", default=None, help="accuracy_runs.csv (scale of the reference run)")
    ap.add_argument("--voxel", type=float, default=0.01, help="voxel size in metres")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.02, 0.05], help="distance thresholds in metres")
    ap.add_argument("--no-icp", action="store_true", help="skip the ICP refinement after camera alignment")
    ap.add_argument("--crop-margin", type=float, default=0.10,
                    help="crop clouds to the reference's 1-99 percentile box grown by this fraction")
    ap.add_argument("--planes", type=int, default=3)
    ap.add_argument("--heatmaps", action="store_true")
    a = ap.parse_args()

    import open3d as o3d

    runs = find_runs(a.runs)
    if not runs:
        sys.exit(f"No runs under {a.runs}")
    scales = load_scales(a.accuracy or Path(a.out) / "accuracy_runs.csv")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.heatmaps:
        (out / "heatmaps").mkdir(exist_ok=True)
    ref_tag = a.reference.replace(":", "-").replace("+", "-")

    rows = []
    for structure in sorted({r["info"]["structure"] for r in runs}):
        ref = pick_reference(runs, structure, a.reference, a.reference_set)
        if ref is None or dense_path(ref) is None or not dense_path(ref).exists():
            print(f"{structure}: no reference run {a.reference} on set {a.reference_set} with a dense cloud; skipped")
            continue
        ref_id = run_id(ref, a.runs)
        k = scales.get(ref_id)
        if k is None:
            print(f"{structure}: WARNING reference has no scale in accuracy_runs.csv; voxel and taus are in "
                  f"reference model units, not metres")
            k = 1.0
        cams_ref = read_run_cameras(ref["path"])
        ref_cloud = load_cloud(dense_path(ref))
        ref_cloud.scale(k, center=np.zeros(3))
        ref_cloud, _ = ref_cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        pts = np.asarray(ref_cloud.points)
        lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
        grow = a.crop_margin * (hi - lo)
        box = (lo - grow, hi + grow)
        ref_cloud = crop_to(ref_cloud, box)
        ref_ds = ref_cloud.voxel_down_sample(a.voxel)
        ref_pts = np.asarray(ref_ds.points)
        print(f"{structure}: reference {ref_id}, scale {k:.5f} m/unit, {len(ref_pts)} voxels")

        for run in runs:
            info = run["info"]
            if info["structure"] != structure:
                continue
            rid = run_id(run, a.runs)
            row = {"run": rid, "structure": structure, "set_label": info["set_label"], "tool": info["tool"],
                   "frontend": info["frontend"], "masks": info.get("masks", False),
                   "repeat": info.get("repeat", 0), "reference": ref_id, "dense_points": None, "voxels": None,
                   "icp_fitness": None, "c2c_median_m": None, "c2c_mean_m": None, "c2c_p90_m": None,
                   "plane_rms_m": None, "n_planes": 0}
            for tau in a.taus:
                row.update({f"precision_{tau:g}": None, f"recall_{tau:g}": None, f"fscore_{tau:g}": None})
            dp = dense_path(run)
            if dp is None or not dp.exists():
                rows.append(row)
                continue
            cloud = load_cloud(dp)
            row["dense_points"] = len(cloud.points)
            if rid == ref_id:
                aligned = cloud
                aligned.scale(k, center=np.zeros(3))
            else:
                al = align_to_reference(read_run_cameras(run["path"]), cams_ref)
                if al is None:
                    print(f"  {rid}: fewer than 3 cameras in common with the reference; skipped")
                    rows.append(row)
                    continue
                aligned = transform_cloud(cloud, al["s"] * k, al["R"], al["t"] * k)
            aligned = crop_to(aligned, box)
            ds = aligned.voxel_down_sample(a.voxel)
            if len(ds.points) == 0:
                rows.append(row)
                continue
            if not a.no_icp and rid != ref_id:
                reg = o3d.pipelines.registration.registration_icp(
                    ds, ref_ds, 3 * a.voxel, np.eye(4),
                    o3d.pipelines.registration.TransformationEstimationPointToPoint())
                ds.transform(reg.transformation)
                aligned.transform(reg.transformation)
                row["icp_fitness"] = float(reg.fitness)
            run_pts = np.asarray(ds.points)
            row["voxels"] = len(run_pts)

            d_run = np.asarray(ds.compute_point_cloud_distance(ref_ds))
            d_ref = np.asarray(ref_ds.compute_point_cloud_distance(ds))
            row.update(c2c_median_m=float(np.median(d_run)), c2c_mean_m=float(d_run.mean()),
                       c2c_p90_m=float(np.percentile(d_run, 90)))
            for tau in a.taus:
                p = float((d_run < tau).mean())
                r = float((d_ref < tau).mean())
                row.update({f"precision_{tau:g}": p, f"recall_{tau:g}": r,
                            f"fscore_{tau:g}": (2 * p * r / (p + r)) if p + r > 0 else 0.0})
            row["plane_rms_m"], row["n_planes"] = plane_rms(ds, threshold=2 * a.voxel, n_planes=a.planes)
            rows.append(row)
            t = a.taus[0]
            print(f"  {rid}: {row['voxels']} voxels, F({t:g}) {row[f'fscore_{t:g}']:.3f}, "
                  f"median C2C {100 * row['c2c_median_m']:.2f} cm")

            if a.heatmaps:
                d_full = np.asarray(aligned.compute_point_cloud_distance(ref_ds))
                x = np.clip(d_full / max(a.taus), 0, 1)
                colors = np.stack([x, 1 - np.abs(2 * x - 1), 1 - x], axis=1)
                aligned.colors = o3d.utility.Vector3dVector(colors)
                name = rid.replace("/", "__") + f"__vs_{ref_tag}.ply"
                o3d.io.write_point_cloud(str(out / "heatmaps" / name), aligned)

    if not rows:
        sys.exit("Nothing evaluated.")
    fname = "clouds_eval.csv" if a.reference == "colmap:sift" else f"clouds_eval_ref-{ref_tag}.csv"
    with open(out / fname, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out / fname}")


if __name__ == "__main__":
    main()
