"""
pick_image_points.py - click the end points of each tape-measured feature in a few photos.

Metric accuracy needs the length of each measured feature in every model. Rather
than picking points by hand in 100+ point clouds, you click the two end points of
each feature once, in 2 to 4 photos where they are clearly visible.
evaluate_accuracy.py then triangulates those clicks with the camera poses of every
run, so each run gets its own model length automatically.

Pick in photos from the densest set (they are in every subset only if you pick
in images that subsample.py kept; spread picks over 3+ photos so that sparse sets
still have at least two registered views of each end point).

Usage:
    python pick_image_points.py --structure building_1 --images <dense set>/images
        --measurements measurements.csv --out image_picks.csv

Controls (window title shows what to click):
    left click   place the current end point (A, then B) in this photo
    right click  remove your last click in this photo
    n / p        next / previous photo
    f / b        next / previous feature
    s            save        q   save and quit
Use the toolbar's zoom and pan; clicks are ignored while zoom or pan is active.

Rows already in --out for this structure are loaded, so you can stop and resume.
Pixels are in raw sensor orientation (EXIF tag ignored), as both pipelines use.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

IMG_EXT = {".jpg", ".jpeg", ".png"}
FIELDS = ["structure", "feature_id", "endpoint", "image", "x", "y"]


def load_features(measurements, structure):
    feats = []
    with open(measurements, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["building"].strip() == structure:
                feats.append({"id": row["feature_id"].strip(), "description": row["description"].strip(),
                              "role": row.get("role", "").strip()})
    return feats


def load_picks(path):
    rows = []
    if Path(path).exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)]
    return rows


def save_picks(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})


def main():
    ap = argparse.ArgumentParser(description="Click feature end points in photos.")
    ap.add_argument("--structure", required=True, help="value of the 'building' column in measurements.csv")
    ap.add_argument("--images", required=True)
    ap.add_argument("--measurements", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import matplotlib.pyplot as plt
    # free the keys this tool uses from matplotlib's default shortcuts
    for keymap in ("keymap.save", "keymap.quit", "keymap.fullscreen", "keymap.pan", "keymap.back",
                   "keymap.forward"):
        if keymap in plt.rcParams:
            plt.rcParams[keymap] = [k for k in plt.rcParams[keymap] if k not in ("s", "q", "f", "p", "b", "n")]

    feats = load_features(a.measurements, a.structure)
    if not feats:
        sys.exit(f"No rows for '{a.structure}' in {a.measurements} (column 'building').")
    photos = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in IMG_EXT)
    if not photos:
        sys.exit(f"No images in {a.images}")
    all_rows = load_picks(a.out)
    others = [r for r in all_rows if r["structure"] != a.structure]
    picks = {}  # (feature_id, image) -> {"A": (x, y), "B": (x, y)}
    for r in all_rows:
        if r["structure"] == a.structure:
            picks.setdefault((r["feature_id"], r["image"]), {})[r["endpoint"]] = (float(r["x"]), float(r["y"]))

    state = {"img": 0, "feat": 0}
    fig, ax = plt.subplots(figsize=(13, 8.5))
    cache = {}

    def image(i):
        if i not in cache:
            bgr = cv2.imread(str(photos[i]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            cache.clear()
            cache[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return cache[i]

    def views(fid, endpoint):
        return sum(1 for (f, _), d in picks.items() if f == fid and endpoint in d)

    def draw(keep_view=False):
        lim = (ax.get_xlim(), ax.get_ylim()) if keep_view else None
        ax.clear()
        ax.imshow(image(state["img"]))
        feat = feats[state["feat"]]
        cur = picks.get((feat["id"], photos[state["img"]].name), {})
        for ep, color in (("A", "lime"), ("B", "red")):
            if ep in cur:
                ax.plot(*cur[ep], "+", color=color, markersize=18, markeredgewidth=2)
                ax.annotate(ep, cur[ep], color=color, fontsize=12, xytext=(8, -8), textcoords="offset points")
        if "A" in cur and "B" in cur:
            ax.plot([cur["A"][0], cur["B"][0]], [cur["A"][1], cur["B"][1]], "-", color="yellow", lw=1)
        nxt = "A" if "A" not in cur else ("B" if "B" not in cur else "done in this photo")
        ax.set_title(f"[{state['feat'] + 1}/{len(feats)}] {feat['id']} ({feat['role']}): {feat['description']}\n"
                     f"photo {state['img'] + 1}/{len(photos)} {photos[state['img']].name} | click: {nxt} | "
                     f"views so far A: {views(feat['id'], 'A')}, B: {views(feat['id'], 'B')}", fontsize=10)
        if lim:
            ax.set_xlim(lim[0])
            ax.set_ylim(lim[1])
        fig.canvas.draw_idle()

    def write():
        rows = list(others)
        for (fid, img), d in sorted(picks.items()):
            for ep, (x, y) in sorted(d.items()):
                rows.append({"structure": a.structure, "feature_id": fid, "endpoint": ep, "image": img,
                             "x": f"{x:.2f}", "y": f"{y:.2f}"})
        save_picks(a.out, rows)
        print(f"Saved {a.out}")

    def on_click(ev):
        if ev.inaxes != ax or (fig.canvas.toolbar is not None and fig.canvas.toolbar.mode):
            return
        key = (feats[state["feat"]]["id"], photos[state["img"]].name)
        cur = picks.setdefault(key, {})
        if ev.button == 1:
            if "A" not in cur:
                cur["A"] = (ev.xdata, ev.ydata)
            elif "B" not in cur:
                cur["B"] = (ev.xdata, ev.ydata)
        elif ev.button == 3 and cur:
            cur.pop("B" if "B" in cur else "A")
        if not cur:
            picks.pop(key, None)
        draw(keep_view=True)

    def on_key(ev):
        if ev.key == "n":
            state["img"] = (state["img"] + 1) % len(photos)
        elif ev.key == "p":
            state["img"] = (state["img"] - 1) % len(photos)
        elif ev.key == "f":
            state["feat"] = (state["feat"] + 1) % len(feats)
        elif ev.key == "b":
            state["feat"] = (state["feat"] - 1) % len(feats)
        elif ev.key == "s":
            write()
            return
        elif ev.key == "q":
            write()
            plt.close(fig)
            return
        else:
            return
        draw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    plt.show()


if __name__ == "__main__":
    main()
