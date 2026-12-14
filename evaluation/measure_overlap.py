"""
measure_overlap.py - the overlap a capture actually achieved, from the images alone.

For each pair of consecutive images (capture order, as in subsample.py) it
matches SIFT features, fits a homography with RANSAC, maps the outline of image
A into image B and measures the shared area. A façade is close to a plane, so the
homography is a good model of how the two views overlap. Nothing here depends on
COLMAP or OpenSfM, so the same number describes a set for every pipeline.

Per pair it reports:
    overlap   area of B covered by A, divided by the area of B (the usual
              photogrammetric definition: "70 % overlap")
    iou       intersection over union of the two image areas
    inliers   RANSAC inliers, and inlier_ratio = inliers / ratio-test matches
Pairs with fewer than --min-inliers inliers count as 0 % overlap.

Usage:
    python measure_overlap.py --images <set>/images [--out <set>/overlap.csv]
    python measure_overlap.py --root <datasets folder>        (every <structure>/<set>/images)

Writes the per-pair CSV next to the images (overlap.csv in the set folder) and,
with --root, one summary row per set in <root>/overlap_summary.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png"}


def capture_order(photos):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    try:
        from subsample import ordered
        return ordered(photos, "exif")
    except ImportError:
        return sorted(photos, key=lambda p: p.name)


def load_gray(path, size):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise IOError(f"Cannot read {path}")
    h, w = img.shape
    s = min(1.0, size / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def polygon_area(poly):
    poly = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def clip_polygon(subject, clip):
    """Sutherland-Hodgman: subject polygon clipped by a convex, counter-clockwise clip polygon."""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def intersect(p, q, a, b):
        x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
        x3, y3, x4, y4 = a[0], a[1], b[0], b[1]
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-12:
            return q
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    output = [tuple(p) for p in subject]
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, output = output, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    output.append(intersect(s, e, a, b))
                output.append(e)
            elif inside(s, a, b):
                output.append(intersect(s, e, a, b))
            s = e
    return output


def pair_overlap(img_a, img_b, sift, min_inliers, ratio=0.8):
    ka, da = sift.detectAndCompute(img_a, None)
    kb, db = sift.detectAndCompute(img_b, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0.0, 0.0, 0, 0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < max(8, min_inliers):
        return 0.0, 0.0, 0, len(good)
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    thr = 0.004 * max(img_b.shape)
    H, inl = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, thr, maxIters=10000, confidence=0.9999)
    if H is None or inl is None or int(inl.sum()) < min_inliers:
        return 0.0, 0.0, int(inl.sum()) if inl is not None else 0, len(good)
    ha, wa = img_a.shape
    hb, wb = img_b.shape
    corners_a = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners_a, H).reshape(-1, 2)
    # Homographies that fold the outline (point behind the camera) give nonsense areas.
    w_h = (H @ np.vstack([corners_a.reshape(-1, 2).T, np.ones(4)]))[2]
    if np.any(w_h <= 0):
        return 0.0, 0.0, int(inl.sum()), len(good)
    if polygon_area(np.vstack([warped, warped[:1]])) <= 0:
        return 0.0, 0.0, int(inl.sum()), len(good)
    # clip polygon must be counter-clockwise (positive shoelace area) for clip_polygon
    rect_b = [(0, 0), (wb, 0), (wb, hb), (0, hb)]
    inter = clip_polygon([tuple(p) for p in warped], rect_b)
    inter_area = polygon_area(inter) if len(inter) >= 3 else 0.0
    area_b = float(wb * hb)
    area_a_in_b = polygon_area(warped)
    union = area_a_in_b + area_b - inter_area
    return inter_area / area_b, (inter_area / union if union > 0 else 0.0), int(inl.sum()), len(good)


def measure_set(images_dir, size, min_inliers, out_csv):
    photos = [p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMG_EXT]
    if len(photos) < 2:
        raise ValueError(f"Need at least two images in {images_dir}")
    photos = capture_order(photos)
    sift = cv2.SIFT_create(nfeatures=8000)
    rows = []
    prev = load_gray(photos[0], size)
    for a, b in zip(photos[:-1], photos[1:]):
        cur = load_gray(b, size)
        ov, iou, n_inl, n_good = pair_overlap(prev, cur, sift, min_inliers)
        rows.append({"image_a": a.name, "image_b": b.name, "overlap": round(ov, 4), "iou": round(iou, 4),
                     "inliers": n_inl, "ratio_matches": n_good,
                     "inlier_ratio": round(n_inl / n_good, 4) if n_good else 0.0})
        print(f"{a.name} -> {b.name}: overlap {100 * ov:5.1f} %, IoU {100 * iou:5.1f} %, {n_inl} inliers")
        prev = cur
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ov = np.array([r["overlap"] for r in rows])
    iou = np.array([r["iou"] for r in rows])
    return {"n_images": len(photos), "n_pairs": len(rows),
            "overlap_median": float(np.median(ov)), "overlap_mean": float(ov.mean()),
            "overlap_p10": float(np.percentile(ov, 10)), "overlap_min": float(ov.min()),
            "iou_median": float(np.median(iou)),
            "pairs_below_20pct": int((ov < 0.2).sum())}


def main():
    ap = argparse.ArgumentParser(description="Measure achieved overlap between consecutive images.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--images", help="one image folder")
    g.add_argument("--root", help="datasets folder with <structure>/<set>/images")
    ap.add_argument("--out", default=None, help="CSV path (default: overlap.csv next to the images folder)")
    ap.add_argument("--size", type=int, default=1600, help="longest side used for matching")
    ap.add_argument("--min-inliers", type=int, default=30)
    a = ap.parse_args()

    if a.images:
        images = Path(a.images)
        out = Path(a.out) if a.out else images.parent / "overlap.csv"
        s = measure_set(images, a.size, a.min_inliers, out)
        print(f"\nMedian overlap {100 * s['overlap_median']:.1f} %, 10th percentile "
              f"{100 * s['overlap_p10']:.1f} %, minimum {100 * s['overlap_min']:.1f} % -> {out}")
        return

    root = Path(a.root)
    summary = []
    for images in sorted(root.glob("*/*/images")):
        structure, set_label = images.parent.parent.name, images.parent.name
        print(f"\n=== {structure}/{set_label} ===")
        try:
            s = measure_set(images, a.size, a.min_inliers, images.parent / "overlap.csv")
        except ValueError as e:
            print(f"skipped: {e}")
            continue
        summary.append({"structure": structure, "set_label": set_label, **s})
    if not summary:
        sys.exit(f"No <structure>/<set>/images folders under {root}")
    out = Path(a.out) if a.out else root / "overlap_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\nSummary: {out}")


if __name__ == "__main__":
    main()
