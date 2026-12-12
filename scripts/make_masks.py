"""
make_masks.py - semantic masks that hide sky, vegetation, people and vehicles.

Part of the overlap-robust front end. Features on these classes rarely match
consistently between views (sky has no texture, trees move and look alike,
people and cars move), so removing them before extraction should raise the
inlier ratio and cut dense-cloud noise.

Model: SegFormer trained on ADE20K (Hugging Face transformers). The weights
download on first use.

Usage:
    python make_masks.py --images <folder of JPGs> --out <mask folder>

Writes two mask sets, because the pipelines read images differently:
    <out>/colmap/<image>.png    raw sensor orientation (COLMAP ignores the EXIF
                                orientation tag when it reads pixels)
    <out>/opensfm/<image>.png   upright orientation (OpenSfM rotates masks by the
                                EXIF tag before using them)
    <out>/preview/<image>.jpg   optional overlay for checking (--preview)
In every mask, 255 = keep features, 0 = ignore. For photos without an EXIF
rotation the two sets are identical.

Pass <out>/colmap to run_colmap.py --masks and to learned_features.py --masks;
pass <out>/opensfm to run_opensfm.py --masks.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png"}
DEFAULT_MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"
# ADE20K class names (model.config.id2label) removed by default.
DEFAULT_CLASSES = ["sky", "tree", "grass", "plant", "flower", "person", "car", "truck",
                   "bus", "van", "bicycle", "minibike", "animal", "flag"]


def read_raw(path):
    """Read pixels as stored in the file, ignoring the EXIF orientation tag."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise IOError(f"Cannot read {path}")
    return img


def exif_orientation(path):
    """EXIF orientation tag (1 to 8), 1 if absent."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.getexif().get(0x0112, 1) or 1)
    except Exception:  # noqa: BLE001
        return 1


def to_upright(arr, orientation):
    """Apply an EXIF orientation to an array stored in raw sensor orientation."""
    if orientation == 2:
        return np.fliplr(arr)
    if orientation == 3:
        return np.rot90(arr, 2)
    if orientation == 4:
        return np.flipud(arr)
    if orientation == 5:
        return np.transpose(arr, (1, 0) + tuple(range(2, arr.ndim)))
    if orientation == 6:
        return np.rot90(arr, -1)
    if orientation == 7:
        return np.rot90(np.transpose(arr, (1, 0) + tuple(range(2, arr.ndim))), 2)
    if orientation == 8:
        return np.rot90(arr, 1)
    return arr


def resolve_class_ids(id2label, names):
    """Map class names to ADE20K ids. Labels may hold several names separated by ';' or ','."""
    ids, found = [], set()
    for idx, label in id2label.items():
        aliases = [t.strip().lower() for t in label.replace(";", ",").split(",")]
        for name in names:
            if name.lower() in aliases:
                ids.append(int(idx))
                found.add(name.lower())
    missing = [n for n in names if n.lower() not in found]
    return sorted(set(ids)), missing


def main():
    ap = argparse.ArgumentParser(description="Make COLMAP and OpenSfM masks for sky, vegetation, people and vehicles.")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES, help="ADE20K class names to mask out")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--size", type=int, default=1024, help="longest side used for segmentation")
    ap.add_argument("--dilate", type=int, default=15, help="grow masked regions by this many pixels (full resolution)")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--preview", action="store_true", help="also write overlay JPGs")
    a = ap.parse_args()

    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    images = Path(a.images)
    photos = sorted(p for p in images.iterdir() if p.suffix.lower() in IMG_EXT)
    if not photos:
        sys.exit(f"No images in {images}")
    out = Path(a.out)
    (out / "colmap").mkdir(parents=True, exist_ok=True)
    (out / "opensfm").mkdir(parents=True, exist_ok=True)
    if a.preview:
        (out / "preview").mkdir(parents=True, exist_ok=True)

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(a.model)
    model = SegformerForSemanticSegmentation.from_pretrained(a.model).to(device).eval()
    class_ids, missing = resolve_class_ids(model.config.id2label, a.classes)
    if missing:
        print(f"WARNING: classes not in this model's labels: {missing}")
    if not class_ids:
        sys.exit("None of the requested classes exist in the model.")
    print(f"Masking {len(class_ids)} classes: "
          + ", ".join(model.config.id2label[i] for i in class_ids))

    kernel = None
    if a.dilate > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.dilate + 1, 2 * a.dilate + 1))

    report = []
    for p in photos:
        raw = read_raw(p)
        h, w = raw.shape[:2]
        scale = a.size / max(h, w)
        small = cv2.resize(raw, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else raw
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits  # 1 x C x h/4 x w/4
        logits = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        labels = logits.argmax(1)[0].cpu().numpy().astype(np.int32)

        drop = np.isin(labels, class_ids).astype(np.uint8)
        if kernel is not None:
            drop = cv2.dilate(drop, kernel)
        mask_raw = np.where(drop > 0, 0, 255).astype(np.uint8)
        orientation = exif_orientation(p)
        mask_up = np.ascontiguousarray(to_upright(mask_raw, orientation))

        cv2.imwrite(str(out / "colmap" / (p.name + ".png")), mask_raw)
        cv2.imwrite(str(out / "opensfm" / (p.name + ".png")), mask_up)
        if a.preview:
            overlay = raw.copy()
            overlay[mask_raw == 0] = (0.4 * overlay[mask_raw == 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
            prev = cv2.resize(overlay, (round(w * min(1, 1280 / max(h, w))), round(h * min(1, 1280 / max(h, w)))))
            cv2.imwrite(str(out / "preview" / (p.stem + ".jpg")), prev, [cv2.IMWRITE_JPEG_QUALITY, 85])
        masked = 100.0 * float((mask_raw == 0).mean())
        report.append((p.name, orientation, masked))
        print(f"{p.name}: orientation {orientation}, {masked:.1f} % masked")

    with open(out / "mask_report.csv", "w", encoding="utf-8") as f:
        f.write("image,exif_orientation,percent_masked\n")
        for name, o, m in report:
            f.write(f"{name},{o},{m:.2f}\n")
    with open(out / "mask_settings.txt", "w", encoding="utf-8") as f:
        f.write(f"model: {a.model}\nclasses: {', '.join(model.config.id2label[i] for i in class_ids)}\n"
                f"segmentation size: {a.size}\ndilate px: {a.dilate}\n")
    print(f"Done: {len(photos)} masks in {out / 'colmap'} and {out / 'opensfm'}")


if __name__ == "__main__":
    main()
