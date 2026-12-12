"""
subsample.py - make lower-overlap image sets from one dense capture.

Capture each structure once at high overlap (about 85-90 %), then keep every
k-th image to make sets with less overlap. All sets share the same photos,
lighting and camera path, so overlap is the only thing that changes.

Usage:
    python subsample.py --images <dense capture folder> --out <structure folder> --steps 1 2 3 4 5

Creates <out>/k1/images, <out>/k2/images, ... (k1 = every image). Images are
hard-linked when possible (no extra disk space), otherwise copied. Capture order
comes from the EXIF DateTimeOriginal tag, falling back to the file name.
Afterwards run evaluation/measure_overlap.py on each set to get the overlap that
was actually achieved.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png"}


def capture_time(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            exif = im.getexif()
            value = exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132)
            sub = exif.get_ifd(0x8769).get(0x9291)  # SubSecTimeOriginal
            if value:
                return f"{value}.{sub or '0'}"
    except Exception:  # noqa: BLE001
        pass
    return None


def ordered(photos, order):
    if order == "name":
        return sorted(photos, key=lambda p: p.name)
    times = {p: capture_time(p) for p in photos}
    if any(t is None for t in times.values()):
        print("WARNING: some images have no EXIF capture time; ordering by file name.")
        return sorted(photos, key=lambda p: p.name)
    return sorted(photos, key=lambda p: (times[p], p.name))


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description="Make every-k-th-image subsets of a dense capture.")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--order", choices=["exif", "name"], default="exif")
    ap.add_argument("--offset", type=int, default=0, help="index of the first image kept (0 = first)")
    a = ap.parse_args()

    photos = [p for p in Path(a.images).iterdir() if p.suffix.lower() in IMG_EXT]
    if not photos:
        sys.exit(f"No images in {a.images}")
    photos = ordered(photos, a.order)
    out = Path(a.out)
    manifest = {"source": str(Path(a.images).resolve()), "order": [p.name for p in photos], "sets": {}}
    for k in a.steps:
        dst = out / f"k{k}" / "images"
        if dst.exists() and any(dst.iterdir()):
            sys.exit(f"{dst} already has files; choose a new --out or delete it.")
        dst.mkdir(parents=True, exist_ok=True)
        keep = photos[a.offset::k]
        for p in keep:
            link_or_copy(p, dst / p.name)
        manifest["sets"][f"k{k}"] = [p.name for p in keep]
        print(f"k{k}: {len(keep)} images -> {dst}")
    with open(out / "subsets.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
