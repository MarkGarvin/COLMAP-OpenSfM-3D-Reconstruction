"""
demo.py - a short end-to-end demo of the project on a few photos.

What it shows, in about 5-10 minutes on the project laptop:
    1. Overlap between consecutive photos, measured from the images
       (evaluation/measure_overlap.py).
    2. Semantic masks of sky, vegetation, people and vehicles
       (scripts/frontend/make_masks.py, SegFormer-B2 on ADE20K).
    3. COLMAP on the photos, without and with masks
       (scripts/frontend/run_colmap.py).
    4. Optionally OpenSfM on the same photos, without and with masks
       (scripts/frontend/run_opensfm.py; needs Docker Desktop running).
    5. A side-by-side table of registered images, sparse points, track length,
       reprojection error and run time, read from each run's metrics.json.

By default the dense stage is skipped so the demo stays short; add --dense to
also build the dense clouds and meshes (much slower).

Usage (from the repository root):
    python demo.py --images demo/images
    python demo.py --images demo/images --opensfm          # also run OpenSfM
    python demo.py --images demo/images --opensfm --dense  # full pipelines

demo/images holds five consecutive photos of the AAI sparse subset. Any folder of
3-15 overlapping photos of one building, in capture order, works.

Output goes to demo_output/<date-time>/:
    overlap.csv          per-pair overlap
    masks/               masks/colmap, masks/opensfm, masks/preview (overlays)
    colmap/, colmap_masks/, opensfm/, opensfm_masks/   one workspace per run
    summary.csv          the comparison table
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
SETTINGS = ["--feature-size", "2400", "--dense-size", "2400"]  # same settings as the report


def step(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)


def run(cmd):
    """Run a project script; return True if it finished without error."""
    print("> " + " ".join(str(c) for c in cmd), flush=True)
    t = time.time()
    ok = subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode == 0
    print(f"  ({'done' if ok else 'FAILED'} in {time.time() - t:.0f} s)", flush=True)
    return ok


def read_metrics(ws):
    p = ws / "metrics.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def rnd(v, nd=2):
    return round(v, nd) if isinstance(v, (int, float)) else v


def fmt(v, nd=2):
    if v is None:
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser(description="End-to-end demo: overlap, masks, COLMAP (and OpenSfM) with and without masks.")
    ap.add_argument("--images", default=str(ROOT / "demo" / "images"), help="folder of photos in capture order")
    ap.add_argument("--out", default=None, help="output folder (default: demo_output/<date-time>)")
    ap.add_argument("--opensfm", action="store_true", help="also run OpenSfM (Docker Desktop must be running)")
    ap.add_argument("--dense", action="store_true", help="also run dense stereo and meshing (slow)")
    ap.add_argument("--no-masks", action="store_true", help="skip the mask step and the masked runs")
    ap.add_argument("--colmap", default=None, help="path to COLMAP.bat / colmap (default: the one in run_colmap.py)")
    a = ap.parse_args()

    images = Path(a.images).resolve()
    photos = sorted(p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if images.is_dir() else []
    if len(photos) < 2:
        sys.exit(f"Need at least 2 photos in {images}")
    out = Path(a.out) if a.out else ROOT / "demo_output" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    print(f"Demo on {len(photos)} photos from {images}\nOutput: {out}")

    extra = SETTINGS + ([] if a.dense else ["--skip-dense"])
    colmap_arg = ["--colmap", a.colmap] if a.colmap else []

    step("1/4  Overlap between consecutive photos (from the images alone)")
    run([PY, ROOT / "evaluation" / "measure_overlap.py", "--images", images, "--out", out / "overlap.csv"])

    masks = out / "masks"
    use_masks = not a.no_masks
    if use_masks:
        step("2/4  Semantic masks (SegFormer-B2): red = ignored when matching")
        use_masks = run([PY, ROOT / "scripts" / "frontend" / "make_masks.py",
                         "--images", images, "--out", masks, "--preview"])
        if use_masks:
            print(f"  Overlays to look at: {masks / 'preview'}")
        else:
            print("  Mask step failed (is PyTorch + transformers installed?); continuing without masked runs.")

    runs = []  # (label, workspace)
    step("3/4  COLMAP" + (" without and with masks" if use_masks else ""))
    for label, mask_dir in [("COLMAP", None), ("COLMAP + masks", masks / "colmap")]:
        if mask_dir is not None and not use_masks:
            continue
        ws = out / ("colmap_masks" if mask_dir else "colmap")
        cmd = [PY, ROOT / "scripts" / "frontend" / "run_colmap.py", "--images", images, "--workspace", ws,
               *extra, *colmap_arg]
        if mask_dir:
            cmd += ["--masks", mask_dir]
        run(cmd)
        runs.append((label, ws))

    if a.opensfm:
        step("4/4  OpenSfM (Docker)" + (" without and with masks" if use_masks else ""))
        for label, mask_dir in [("OpenSfM", None), ("OpenSfM + masks", masks / "opensfm")]:
            if mask_dir is not None and not use_masks:
                continue
            ws = out / ("opensfm_masks" if mask_dir else "opensfm")
            cmd = [PY, ROOT / "scripts" / "frontend" / "run_opensfm.py", "--images", images, "--workspace", ws,
                   *extra, "--processes", "8", *colmap_arg]
            if mask_dir:
                cmd += ["--masks", mask_dir]
            run(cmd)
            if not (ws / "metrics.json").exists():  # older opensfm_stats.py: fill it in from the run
                run([PY, ROOT / "evaluation" / "fill_missing_metrics.py", "--runs", out])
            runs.append((label, ws))
    else:
        step("4/4  OpenSfM skipped (add --opensfm to run it; needs Docker Desktop)")

    step("Results")
    cols = ["run", "registered", "input_images", "models", "sparse_points", "track_length", "reproj_px", "dense_points", "time_min"]
    rows = []
    for label, ws in runs:
        m = read_metrics(ws)
        if m is None:
            rows.append({"run": label, "registered": "failed"})
            continue
        rows.append({
            "run": label,
            "registered": m.get("registered"),
            "input_images": m.get("n_input"),
            "models": m.get("n_models"),
            "sparse_points": m.get("sparse_points"),
            "track_length": rnd(m.get("mean_track_length")),
            "reproj_px": rnd(m.get("reprojection_error_px_mean")),
            "dense_points": m.get("dense_points"),
            "time_min": rnd(m["total_time_s"] / 60) if m.get("total_time_s") else None,
        })
    widths = [16, 12, 14, 8, 15, 14, 11, 14, 9]
    print("".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("".join(fmt(r.get(c)).ljust(w) for c, w in zip(cols, widths)))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nTable saved to {out / 'summary.csv'}")
    print("Open the sparse models in MeshLab or the COLMAP GUI from each run folder"
          + ("; dense clouds are dense/fused.ply (COLMAP) and merged.ply (OpenSfM)." if a.dense else "."))


if __name__ == "__main__":
    main()
