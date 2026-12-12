"""
learned_features.py - ALIKED features + LightGlue matches for OpenSfM.

Part of the overlap-robust front end. COLMAP 4.x has ALIKED + LightGlue built in
(run_colmap.py --frontend aliked). OpenSfM v0.5.1 does not, so this script makes
the same kind of features and matches on the host (GPU if available) and saves
them in a neutral format. run_opensfm.py --frontend learned then converts them
to OpenSfM's own files inside the container (opensfm_import_learned.py) and skips
OpenSfM's detect_features and match_features.

Uses the reference implementation of ALIKED and LightGlue
(https://github.com/cvg/LightGlue). Install once:
    pip install git+https://github.com/cvg/LightGlue.git

Usage:
    python learned_features.py --images <folder of JPGs> --out <folder>
        [--masks <masks/colmap folder from make_masks.py>]

Pixels are read in raw sensor orientation (EXIF tag ignored), as OpenSfM does.
Every image pair is matched (exhaustive, like the other runs). Matches are then
verified geometrically: a fundamental matrix is fitted with MAGSAC++ using the
same threshold OpenSfM uses (robust_matching_threshold = 0.004 of the image
size), and pairs with fewer than --min-inliers inliers are dropped (OpenSfM's
robust_matching_min_match = 20).

Output:
    <out>/features/<image>.npz  keypoints (N x 2, full-resolution pixels), descriptors
                                (N x D float32), scores (N), colors (N x 3 uint8 RGB),
                                width, height
    <out>/matches.npz           images (names), pairs (P x 2 image indices),
                                offsets (P + 1), matches (M x 2 feature indices)
    <out>/settings.json         settings and per-pair statistics summary
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png"}


def read_raw_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise IOError(f"Cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser(description="ALIKED + LightGlue features and matches for OpenSfM.")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--masks", default=None, help="raw-orientation masks (masks/colmap), black = ignore")
    ap.add_argument("--feature-size", type=int, default=2048, help="longest side for extraction (keep equal to the other runs)")
    ap.add_argument("--max-keypoints", type=int, default=4096)
    ap.add_argument("--detection-threshold", type=float, default=0.2, help="ALIKED score threshold (COLMAP default min_score is 0.2)")
    ap.add_argument("--match-threshold", type=float, default=0.1, help="LightGlue filter threshold (COLMAP default 0.1)")
    ap.add_argument("--ransac-threshold", type=float, default=0.004, help="fraction of the longest image side")
    ap.add_argument("--min-inliers", type=int, default=20)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    try:
        from lightglue import ALIKED, LightGlue
    except ImportError:
        sys.exit("The lightglue package is missing. Install it with:\n"
                 "    pip install git+https://github.com/cvg/LightGlue.git")

    images = Path(a.images)
    photos = sorted(p for p in images.iterdir() if p.suffix.lower() in IMG_EXT)
    if len(photos) < 2:
        sys.exit(f"Need at least two images in {images}")
    masks = Path(a.masks) if a.masks else None
    if masks is not None:
        missing = [p.name for p in photos if not (masks / (p.name + ".png")).exists()]
        if missing:
            sys.exit(f"{len(missing)} images have no mask in {masks}, e.g. {missing[0]}.png")

    out = Path(a.out)
    (out / "features").mkdir(parents=True, exist_ok=True)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    extractor = ALIKED(max_num_keypoints=a.max_keypoints,
                       detection_threshold=a.detection_threshold).eval().to(device)
    matcher = LightGlue(features="aliked", filter_threshold=a.match_threshold).eval().to(device)
    print(f"Device: {device}; {len(photos)} images; {len(photos) * (len(photos) - 1) // 2} pairs")

    # ---------- Features ----------
    t0 = time.time()
    feats = []
    for p in photos:
        rgb = read_raw_rgb(p)
        h, w = rgb.shape[:2]
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)
        with torch.no_grad():
            f = extractor.extract(tensor, resize=a.feature_size)
        kpts = f["keypoints"][0].cpu().numpy().astype(np.float32)
        desc = f["descriptors"][0].cpu().numpy().astype(np.float32)
        scores = f["keypoint_scores"][0].cpu().numpy().astype(np.float32)

        if masks is not None:
            m = cv2.imread(str(masks / (p.name + ".png")), cv2.IMREAD_GRAYSCALE)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            xi = np.clip(np.round(kpts[:, 0]).astype(int), 0, w - 1)
            yi = np.clip(np.round(kpts[:, 1]).astype(int), 0, h - 1)
            keep = m[yi, xi] > 0
            kpts, desc, scores = kpts[keep], desc[keep], scores[keep]

        xi = np.clip(np.round(kpts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(kpts[:, 1]).astype(int), 0, h - 1)
        colors = rgb[yi, xi].astype(np.uint8)
        np.savez(out / "features" / (p.name + ".npz"), keypoints=kpts, descriptors=desc,
                 scores=scores, colors=colors, width=np.int32(w), height=np.int32(h))
        feats.append({
            "keypoints": torch.from_numpy(kpts)[None].to(device),
            "descriptors": torch.from_numpy(desc)[None].to(device),
            "image_size": torch.tensor([[w, h]], dtype=torch.float32, device=device),
            "w": w, "h": h, "n": len(kpts),
        })
        print(f"{p.name}: {len(kpts)} keypoints")
    t_feat = time.time() - t0

    # ---------- Matching + geometric verification ----------
    t0 = time.time()
    pairs, offsets, all_matches = [], [0], []
    raw_counts, inlier_counts = [], []
    for i, j in itertools.combinations(range(len(photos)), 2):
        fi, fj = feats[i], feats[j]
        if fi["n"] < 8 or fj["n"] < 8:
            continue
        with torch.no_grad():
            res = matcher({"image0": {k: fi[k] for k in ("keypoints", "descriptors", "image_size")},
                           "image1": {k: fj[k] for k in ("keypoints", "descriptors", "image_size")}})
        m = res["matches"][0].cpu().numpy().astype(np.int64)
        raw_counts.append(len(m))
        if len(m) < a.min_inliers:
            continue
        p0 = fi["keypoints"][0].cpu().numpy()[m[:, 0]]
        p1 = fj["keypoints"][0].cpu().numpy()[m[:, 1]]
        thr = a.ransac_threshold * max(fi["w"], fi["h"], fj["w"], fj["h"])
        F, inl = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, thr, 0.9999, 10000)
        if F is None or inl is None:
            continue
        inl = inl.ravel().astype(bool)
        if inl.sum() < a.min_inliers:
            continue
        good = m[inl].astype(np.int32)
        pairs.append((i, j))
        all_matches.append(good)
        offsets.append(offsets[-1] + len(good))
        inlier_counts.append(int(inl.sum()))
    t_match = time.time() - t0

    np.savez(out / "matches.npz",
             images=np.array([p.name for p in photos]),
             pairs=np.array(pairs, dtype=np.int32).reshape(-1, 2),
             offsets=np.array(offsets, dtype=np.int64),
             matches=(np.concatenate(all_matches) if all_matches else np.zeros((0, 2), np.int32)))
    if masks is not None:
        (out / "used_masks.txt").write_text(str(masks.resolve()) + "\n", encoding="utf-8")

    settings = {
        "extractor": "ALIKED (cvg/LightGlue implementation, aliked-n16)",
        "matcher": "LightGlue (aliked weights)",
        "feature_size": a.feature_size,
        "max_keypoints": a.max_keypoints,
        "detection_threshold": a.detection_threshold,
        "match_threshold": a.match_threshold,
        "verification": f"fundamental matrix, MAGSAC++, threshold {a.ransac_threshold} x longest side",
        "min_inliers": a.min_inliers,
        "masks": str(masks) if masks else None,
        "device": device,
        "n_images": len(photos),
        "n_pairs_tested": len(raw_counts),
        "n_pairs_kept": len(pairs),
        "mean_keypoints": float(np.mean([f["n"] for f in feats])),
        "mean_raw_matches": float(np.mean(raw_counts)) if raw_counts else 0.0,
        "mean_inliers_kept_pairs": float(np.mean(inlier_counts)) if inlier_counts else 0.0,
        "time_features_s": round(t_feat, 1),
        "time_matching_s": round(t_match, 1),
    }
    with open(out / "settings.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    print(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
