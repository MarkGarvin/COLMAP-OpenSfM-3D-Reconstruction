"""
find_spacing.py - find the image spacing that gives a target overlap, and make that set.

For each building's full capture it tries keeping about every k-th photo
(evenly spaced, first and last always kept), measures the overlap between the
consecutive photos of that subset exactly as measure_overlap.py does (SIFT at
1600 px, homography with MAGSAC++, share of B covered by A, pairs under 30
inliers count as 0) and prints a table. Features are computed once per photo,
so trying many spacings takes a few minutes and runs no reconstruction.

With --make it copies, for each building, the subset whose median overlap is
closest to --target (or the k you give with --k aai=6 church=4 ...) to
    <datasets>/<building>_sparse/                   (input for the run scripts)
    <eval-datasets>/<building>/sparse/images/       (for measure_overlap / collect_results)

Usage:
    python evaluation\\find_spacing.py --datasets "$HOME\\Project-Data\\datasets"
    python evaluation\\find_spacing.py --datasets ... --eval-datasets ... --make
    python evaluation\\find_spacing.py --datasets ... --eval-datasets ... --make --k aai=6 church=4 wvc=5
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_overlap import clip_polygon, load_gray, polygon_area  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}


def features(paths, size):
    sift = cv2.SIFT_create(nfeatures=8000)
    out = []
    for i, p in enumerate(paths):
        img = load_gray(p, size)
        kp, des = sift.detectAndCompute(img, None)
        pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
        out.append((pts, des, img.shape))
        print(f"\r  features {i + 1}/{len(paths)}", end="", flush=True)
    print()
    return out


def overlap(fa, fb, min_inliers=30, ratio=0.8):
    pa_all, da, sa = fa
    pb_all, db, sb = fb
    if da is None or db is None or len(pa_all) < 8 or len(pb_all) < 8:
        return 0.0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < max(8, min_inliers):
        return 0.0
    pa = np.float32([pa_all[m.queryIdx] for m in good])
    pb = np.float32([pb_all[m.trainIdx] for m in good])
    H, inl = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, 0.004 * max(sb), maxIters=10000, confidence=0.9999)
    if H is None or inl is None or int(inl.sum()) < min_inliers:
        return 0.0
    ha, wa = sa
    hb, wb = sb
    corners = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]).reshape(-1, 1, 2)
    if np.any((H @ np.vstack([corners.reshape(-1, 2).T, np.ones(4)]))[2] <= 0):
        return 0.0
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    if polygon_area(np.vstack([warped, warped[:1]])) <= 0:
        return 0.0
    inter = clip_polygon([tuple(p) for p in warped], [(0, 0), (wb, 0), (wb, hb), (0, hb)])
    return (polygon_area(inter) if len(inter) >= 3 else 0.0) / float(wb * hb)


def subset_indices(n, k):
    """Evenly spaced indices about k apart, first and last included."""
    m = max(2, int(round((n - 1) / k)) + 1)
    return sorted({int(round(i * (n - 1) / (m - 1))) for i in range(m)})


def main():
    ap = argparse.ArgumentParser(description="Image spacing for a target overlap.")
    ap.add_argument("--datasets", required=True, help="folder with the <building>_80overlap folders")
    ap.add_argument("--eval-datasets", default=None)
    ap.add_argument("--buildings", nargs="+", default=["aai", "church", "wvc"])
    ap.add_argument("--full-suffix", default="_80overlap")
    ap.add_argument("--target", type=float, default=0.55)
    ap.add_argument("--lookahead", type=int, default=20, help="greedy: how many later photos to try")
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--size", type=int, default=1600)
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--k", nargs="*", default=[], help="override, e.g. aai=6 church=4")
    ap.add_argument("--label", default="sparse")
    ap.add_argument("--pick", choices=["target", "connected", "greedy"], default="target",
                    help="target: median closest to --target; connected: the sparsest spacing whose "
                         "consecutive pairs all still match (no 0%% pairs); greedy: from each kept photo "
                         "jump to the furthest later photo whose overlap is still >= --target")
    a = ap.parse_args()

    forced = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.k}
    data = Path(a.datasets)
    for b in a.buildings:
        full = data / f"{b}{a.full_suffix}"
        photos = sorted([p for p in full.iterdir() if p.suffix.lower() in IMG_EXT], key=lambda p: p.name)
        n = len(photos)
        print(f"\n=== {b}: {n} photos in {full.name} ===")
        feats = features(photos, a.size)
        rows = []
        print(f"  {'k':>3} {'photos':>7} {'median':>8} {'10th pct':>9} {'min':>6} {'failed pairs':>13}")
        for k in range(1, a.kmax + 1):
            idx = subset_indices(n, k)
            if len(idx) < 3:
                break
            o = np.array([overlap(feats[i], feats[j]) for i, j in zip(idx[:-1], idx[1:])])
            rows.append((k, idx, float(np.median(o)), float(np.percentile(o, 10)), float(o.min()), int((o == 0).sum())))
            r = rows[-1]
            print(f"  {k:>3} {len(idx):>7} {100 * r[2]:>7.1f}% {100 * r[3]:>8.1f}% {100 * r[4]:>5.1f}% "
                  f"{r[5]:>8}/{len(idx) - 1}", flush=True)
        if a.pick == "greedy" and b not in forced:
            cache = {}

            def ov(i, j):
                if (i, j) not in cache:
                    cache[(i, j)] = overlap(feats[i], feats[j])
                return cache[(i, j)]

            idx, i = [0], 0
            while i < n - 1:
                best = i + 1
                for j in range(i + 1, min(n, i + 1 + a.lookahead)):
                    if ov(i, j) >= a.target:
                        best = j
                idx.append(best)
                i = best
            o = np.array([ov(x, y) for x, y in zip(idx[:-1], idx[1:])])
            print("  greedy picks: " + ", ".join(photos[x].stem for x in idx))
            for x, y, v in zip(idx[:-1], idx[1:], o):
                print(f"    {photos[x].stem} -> {photos[y].stem}: {100 * v:5.1f}%")
            rows.append(("greedy", idx, float(np.median(o)), float(np.percentile(o, 10)), float(o.min()),
                         int((o == 0).sum())))
            pick = rows[-1]
        elif b in forced:
            pick = next((r for r in rows if r[0] == forced[b]), None)
        elif a.pick == "connected":
            ok = [r for r in rows if r[5] == 0]
            pick = ok[-1] if ok else None
        else:
            pick = min(rows, key=lambda r: abs(r[2] - a.target)) if rows else None
        if pick is None:
            print("  no usable spacing")
            continue
        k, idx, med = pick[0], pick[1], pick[2]
        rule = {"connected": "sparsest fully connected", "greedy": f"greedy, every pair >= {100 * a.target:.0f}% where possible",
                "target": f"closest to {100 * a.target:.0f}%"}[a.pick] if b not in forced else "k given"
        print(f"  -> {rule}: k = {k}, {len(idx)} photos, median overlap {100 * med:.1f}%, "
              f"min {100 * pick[4]:.1f}%")
        if a.make:
            dst = data / f"{b}_{a.label}"
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True)
            for i in idx:
                shutil.copy2(photos[i], dst / photos[i].name)
            print(f"  made {dst} ({len(idx)} photos)")
            if a.eval_datasets:
                ev = Path(a.eval_datasets) / b / a.label / "images"
                if ev.parent.exists():
                    shutil.rmtree(ev.parent)
                ev.mkdir(parents=True)
                for i in idx:
                    shutil.copy2(photos[i], ev / photos[i].name)
                print(f"  made {ev}")


if __name__ == "__main__":
    main()
