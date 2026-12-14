#!/usr/bin/env python3
"""Metrics for one OpenSfM (v0.5.1) dataset folder.

Run inside the opensfm-cpu container (run_opensfm.ps1 does this for you):
    python3 /scripts/opensfm_stats.py /data

Reports: input images, models, registered images, sparse points, reprojection error
(OpenSfM stores it in normalised units; converted to pixels by multiplying by the
camera's longest side, so it is comparable with COLMAP's pixel error), dense points,
mesh size.
"""
import json
import math
import os
import sys

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def ply_header(path):
    if not os.path.exists(path):
        return None
    info = {"vertices": None, "faces": None, "props": []}
    with open(path, "rb") as f:
        for _ in range(200):
            line = f.readline()
            if not line:
                break
            s = line.decode("ascii", "replace").strip()
            if s.startswith("element vertex"):
                info["vertices"] = int(s.split()[2])
            elif s.startswith("element face"):
                info["faces"] = int(s.split()[2])
            elif s.startswith("property") and info["faces"] is None:
                info["props"].append(s.split()[-1])
            if s == "end_header":
                break
    info["mb"] = round(os.path.getsize(path) / 1e6, 2)
    return info


def describe_ply(label, path):
    h = ply_header(path)
    if h is None:
        print(f"{label:<17}missing ({path})")
        return
    txt = f"{h['vertices']} points/vertices"
    if h["faces"] is not None:
        txt += f", {h['faces']} faces"
    txt += f", {h['mb']} MB"
    if "nx" in h["props"]:
        txt += ", has normals"
    print(f"{label:<17}{txt}")


def stats(values):
    if not values:
        return "n/a"
    v = sorted(values)
    mean = sum(v) / len(v)
    rms = math.sqrt(sum(x * x for x in v) / len(v))
    med = v[len(v) // 2]
    return f"mean {mean:.3f}, median {med:.3f}, RMS {rms:.3f} (n = {len(v)})"


def reprojection_from_tracks(d):
    """Recompute reprojection errors with the OpenSfM library: project each
    reconstructed point into every image that observed it and compare with the
    detected feature position. Uses the largest model. Returns
    (normalised errors, pixel errors, observation count)."""
    norm, px, obs = [], [], 0
    sys.path.insert(0, "/source/OpenSfM")
    try:
        import numpy as np
        from opensfm import dataset
        data = dataset.DataSet(d)
        recs = data.load_reconstruction()
        rec = max(recs, key=lambda r: len(r.shots))
    except Exception as e:  # noqa: BLE001
        print(f"Reprojection: could not load reconstruction with OpenSfM ({e})")
        return norm, px, obs

    def add(shot, point_id, feat_xy):
        nonlocal obs
        if point_id not in rec.points:
            return
        cam = shot.camera
        proj = shot.project(rec.points[point_id].coordinates)
        n = float(np.linalg.norm(np.asarray(proj)[:2] - np.asarray(feat_xy)[:2]))
        norm.append(n)
        px.append(n * max(cam.width, cam.height))
        obs += 1

    # Newer layout (tracks manager)
    try:
        tm = data.load_tracks_manager()
        for shot_id, shot in rec.shots.items():
            for track_id, ob in tm.get_shot_observations(shot_id).items():
                add(shot, track_id, ob.point)
        return norm, px, obs
    except Exception as e:  # noqa: BLE001
        first_error = e

    # Older layout (networkx tracks graph)
    try:
        graph = data.load_tracks_graph()
        for shot_id, shot in rec.shots.items():
            if shot_id not in graph:
                continue
            for track_id, edge in graph[shot_id].items():
                add(shot, track_id, edge["feature"])
    except Exception as e:  # noqa: BLE001
        print(f"Reprojection: could not read tracks ({first_error}; {e})")
    return norm, px, obs


def main(d):
    img_dir = os.path.join(d, "images")
    n_input = len([f for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT)]) if os.path.isdir(img_dir) else 0
    print("OpenSfM metrics")
    print(f"Input images:    {n_input}")

    rec_path = os.path.join(d, "reconstruction.json")
    recs = json.load(open(rec_path)) if os.path.exists(rec_path) else []
    print(f"Sparse models:   {len(recs)}")
    for i, r in enumerate(recs):
        print(f"  model {i}: {len(r['shots'])} registered images, {len(r['points'])} points")

    if recs:
        best = max(recs, key=lambda r: len(r["shots"]))
        reg = len(best["shots"])
        rate = 100.0 * reg / n_input if n_input else float("nan")
        print(f"Registration:    {reg} / {n_input} images = {rate:.1f} % (largest model)")
        print(f"Sparse points:   {len(best['points'])} (largest model)")

        for cid, cam in best["cameras"].items():
            keys = ["projection_type", "width", "height", "focal", "k1", "k2"]
            parts = [f"{k}={cam[k]:.4f}" if isinstance(cam.get(k), float) else f"{k}={cam.get(k)}" for k in keys if k in cam]
            print(f"Camera:          {', '.join(parts)}")

        norm, px, obs = [], [], 0
        source = None
        for p in best["points"].values():
            if "reprojection_errors" in p:
                source = "per observation"
                for shot_id, e in p["reprojection_errors"].items():
                    shot = best["shots"].get(shot_id)
                    if shot is None:
                        continue
                    cam = best["cameras"][shot["camera"]]
                    scale = max(cam.get("width", 0), cam.get("height", 0))
                    n = math.hypot(e[0], e[1])
                    norm.append(n)
                    if scale:
                        px.append(n * scale)
                    obs += 1
            elif "reprojection_error" in p:
                source = "per point (stored average)"
                cam = next(iter(best["cameras"].values()))
                scale = max(cam.get("width", 0), cam.get("height", 0))
                n = float(p["reprojection_error"])
                norm.append(n)
                if scale:
                    px.append(n * scale)
        if not source:
            norm, px, obs = reprojection_from_tracks(d)
            if norm:
                source = "recomputed from tracks (per observation)"
        if source:
            print(f"Reprojection error source: {source}")
            print(f"Reprojection error (normalised): {stats(norm)}")
            print(f"Reprojection error (pixels):     {stats(px)}")
            if obs:
                print(f"Observations:    {obs}, mean track length {obs / max(len(best['points']), 1):.2f}")
        else:
            print("Reprojection error: could not be computed (see messages above)")

    dm_dir = os.path.join(d, "undistorted", "depthmaps")
    if os.path.isdir(dm_dir):
        n_dm = len([f for f in os.listdir(dm_dir) if f.endswith(".pruned.npz")])
        print(f"Depth maps:      {n_dm} pruned depth maps")

    describe_ply("Sparse PLY:", os.path.join(d, "reconstruction.ply"))
    describe_ply("Dense merged:", os.path.join(dm_dir, "merged.ply"))
    describe_ply("Poisson mesh:", os.path.join(d, "meshed-poisson.ply"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/data")
