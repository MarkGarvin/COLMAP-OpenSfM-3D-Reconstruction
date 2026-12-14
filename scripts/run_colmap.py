"""
run_colmap.py - one controlled COLMAP experiment, written in Python.

It drives COLMAP's command-line tools (the same colmap.exe the GUI uses), so the
NVIDIA GPU is still used for feature extraction, matching and dense stereo.

Easiest: edit IMAGE_FOLDER below and press VS Code's "Run Python File" button.

Or from PowerShell:
    python run_colmap.py --images <folder of JPGs> --workspace <new empty folder>

Optional:
    --feature-size 2048   longest image side for SIFT features   (keep equal to OpenSfM)
    --dense-size   1600   longest image side for dense stereo     (keep equal to OpenSfM)
    --colmap       path to COLMAP.bat

Outputs in the workspace:
    summary.txt         settings, per-step times, registered images, points, reprojection error, file sizes
    colmap_log.txt      full COLMAP console output
    inputs_sha256.txt   checksums of the input photos
    sparse/N/           sparse model(s);  sparse.ply
    dense/fused.ply     dense point cloud
    dense/meshed-poisson.ply, dense/meshed-delaunay.ply
"""
import argparse
import datetime
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path


# ======================= EDIT THESE, THEN PRESS RUN ========================
# Folder with your photos (JPG). Put an r in front of the quotes. Examples:
#   r"C:\Users\Garry\Project-Data\datasets\sign\high\images"
#   r"G:\My Drive\3D-Project\sign\high"     (Google Drive for desktop)
IMAGE_FOLDER = r"C:\Users\Garry\Project-Data\datasets\church_80overlap"

# Where the results go. None = make a new folder automatically under
# C:\Users\Garry\Project-Data\runs\  named <photos>_colmap_<date-time>
OUTPUT_FOLDER = None
# ===========================================================================

IMG_EXT = {".jpg", ".jpeg", ".png"}
DEFAULT_COLMAP = Path.home() / "Downloads" / "colmap-x64-windows-cuda" / "COLMAP.bat"


class Runner:
    def __init__(self, colmap, workspace):
        self.colmap = str(colmap)
        self.log_path = workspace / "colmap_log.txt"
        self.summary_path = workspace / "summary.txt"

    def summary(self, text=""):
        print(text, flush=True)
        with open(self.summary_path, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def capture(self, *args):
        """Run COLMAP and return its output as text (no timing)."""
        p = subprocess.run([self.colmap, *args], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, errors="replace")
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(p.stdout)
        return p.stdout

    def step(self, name, *args):
        """Run one COLMAP command, stream its output, log it, and time it."""
        print(f"\n=== {name} ===", flush=True)
        t0 = time.time()
        with open(self.log_path, "a", encoding="utf-8") as log:
            log.write(f"\n=== {name} ===\n")
            p = subprocess.Popen([self.colmap, *args], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors="replace")
            for line in p.stdout:
                print(line, end="", flush=True)
                log.write(line)
            p.wait()
        sec = time.time() - t0
        self.summary(f"TIME  {name:<20} {sec:9.1f} s   (exit code {p.returncode})")
        return p.returncode



def auto_output_folder(images, tool):
    """New, unique results folder, e.g. runs/sign_high_colmap_20261211-1430."""
    parts = [p for p in Path(images).parts if p.lower() != "images"][-2:]
    name = "_".join(parts).replace(":", "").replace(" ", "-")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path.home() / "Project-Data" / "runs" / f"{name}_colmap_{stamp}"


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def ply_counts(path):
    if not path.exists():
        return "missing"
    with open(path, "rb") as f:
        header = f.read(4096).decode("ascii", "replace")
    v = re.search(r"element vertex (\d+)", header)
    fc = re.search(r"element face (\d+)", header)
    txt = f"{v.group(1)} points/vertices" if v else "vertex count unknown"
    if fc:
        txt += f", {fc.group(1)} faces"
    return f"{txt}, {path.stat().st_size / 1e6:.2f} MB"


def main():
    ap = argparse.ArgumentParser(description="Run one COLMAP experiment.")
    ap.add_argument("--images", default=None, help="folder containing the photos (default: IMAGE_FOLDER at top of file)")
    ap.add_argument("--workspace", default=None, help="new, empty output folder (default: automatic)")
    ap.add_argument("--feature-size", type=int, default=2048)
    ap.add_argument("--dense-size", type=int, default=1600)
    ap.add_argument("--colmap", default=str(DEFAULT_COLMAP))
    a = ap.parse_args()

    colmap = Path(a.colmap)
    images = Path(a.images or IMAGE_FOLDER).resolve()
    ws_choice = a.workspace or OUTPUT_FOLDER
    ws = Path(ws_choice).resolve() if ws_choice else auto_output_folder(images, "colmap")
    if not colmap.exists():
        fail(f"COLMAP.bat not found: {colmap}")
    if not images.is_dir():
        fail(f"Image folder not found: {images}")
    if (ws / "database.db").exists():
        fail("This workspace already contains database.db. Use a new, empty workspace folder.")
    photos = sorted(p for p in images.iterdir() if p.suffix.lower() in IMG_EXT)
    if not photos:
        fail(f"No .jpg/.jpeg/.png files in {images}")

    ws.mkdir(parents=True, exist_ok=True)
    db, sparse, dense = ws / "database.db", ws / "sparse", ws / "dense"
    r = Runner(colmap, ws)

    # ---------- Header ----------
    version = " | ".join(r.capture("help").strip().splitlines()[:3])
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        gpu = "nvidia-smi not available"

    r.summary("COLMAP experiment summary")
    r.summary(f"Date:            {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    r.summary(f"Computer:        {os.environ.get('COMPUTERNAME', '')}")
    r.summary(f"GPU:             {gpu}")
    r.summary(f"COLMAP:          {version}")
    r.summary(f"Python:          {sys.version.split()[0]}")
    r.summary(f"Image folder:    {images}")
    r.summary(f"Input images:    {len(photos)}")
    r.summary(f"Settings:        single camera = yes, exhaustive matching, FeatureSize = {a.feature_size}, "
              f"DenseSize = {a.dense_size}, geometric consistency = yes")
    r.summary()

    with open(ws / "inputs_sha256.txt", "w", encoding="utf-8") as f:
        for p in photos:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest().upper()}  {p.name}\n")

    # ---------- 1. Features ----------
    extract = ["feature_extractor", "--database_path", str(db), "--image_path", str(images),
               "--ImageReader.single_camera", "1"]
    m = re.search(r"--([A-Za-z]+)\.max_image_size", r.capture("feature_extractor", "-h"))
    if m:
        extract += [f"--{m.group(1)}.max_image_size", str(a.feature_size)]
    else:
        r.summary("WARNING: max_image_size option not found; COLMAP default feature resolution used.")
    if r.step("feature_extractor", *extract):
        fail("Feature extraction failed. See colmap_log.txt")

    # ---------- 2. Matching ----------
    if r.step("exhaustive_matcher", "exhaustive_matcher", "--database_path", str(db)):
        fail("Matching failed. See colmap_log.txt")

    # ---------- 3. Sparse ----------
    sparse.mkdir(exist_ok=True)
    if r.step("mapper", "mapper", "--database_path", str(db), "--image_path", str(images),
              "--output_path", str(sparse)):
        fail("Mapper failed. See colmap_log.txt")

    models = sorted(d for d in sparse.iterdir() if d.is_dir())
    if not models:
        fail("Sparse reconstruction produced no model (too few matching photos?).")

    r.summary()
    r.summary(f"Sparse models found: {len(models)}")
    best, best_reg, best_out = None, -1, ""
    for mdl in models:
        out = r.capture("model_analyzer", "--path", str(mdl))
        mm = re.search(r"Registered images:\s*(\d+)", out) or re.search(r"Images:\s*(\d+)", out)
        reg = int(mm.group(1)) if mm else 0
        r.summary(f"  model {mdl.name}: {reg} registered images")
        if reg > best_reg:
            best, best_reg, best_out = mdl, reg, out

    r.summary(f"Largest model:   {best}")
    r.summary(f"Registration:    {best_reg} / {len(photos)} images = {100 * best_reg / len(photos):.1f} %")
    r.summary("model_analyzer output for largest model:")
    keys = re.compile(r"Cameras|Images|Registered|Points|Observations|track length|per image|reprojection")
    for line in best_out.splitlines():
        if keys.search(line):
            r.summary("  " + re.sub(r"^.*\]\s*", "", line))
    r.summary()

    sparse_ply = ws / "sparse.ply"
    r.step("model_converter", "model_converter", "--input_path", str(best),
           "--output_path", str(sparse_ply), "--output_type", "PLY")

    # ---------- 4. Dense ----------
    if r.step("image_undistorter", "image_undistorter", "--image_path", str(images),
              "--input_path", str(best), "--output_path", str(dense),
              "--output_type", "COLMAP", "--max_image_size", str(a.dense_size)):
        fail("Undistortion failed. See colmap_log.txt")
    if r.step("patch_match_stereo", "patch_match_stereo", "--workspace_path", str(dense),
              "--workspace_format", "COLMAP", "--PatchMatchStereo.geom_consistency", "true"):
        fail("PatchMatch stereo failed. See colmap_log.txt")
    fused = dense / "fused.ply"
    if r.step("stereo_fusion", "stereo_fusion", "--workspace_path", str(dense),
              "--workspace_format", "COLMAP", "--input_type", "geometric", "--output_path", str(fused)):
        fail("Stereo fusion failed. See colmap_log.txt")

    # ---------- 5. Meshes (a failure here does not stop the run) ----------
    poisson, delaunay = dense / "meshed-poisson.ply", dense / "meshed-delaunay.ply"
    r.step("poisson_mesher", "poisson_mesher", "--input_path", str(fused), "--output_path", str(poisson))
    r.step("delaunay_mesher", "delaunay_mesher", "--input_path", str(dense), "--output_path", str(delaunay))

    # ---------- 6. Results ----------
    r.summary()
    r.summary(f"Sparse PLY:      {ply_counts(sparse_ply)}")
    r.summary(f"Dense fused.ply: {ply_counts(fused)}")
    r.summary(f"Poisson mesh:    {ply_counts(poisson)}")
    r.summary(f"Delaunay mesh:   {ply_counts(delaunay)}")
    r.summary()
    r.summary(f"Done. Summary: {r.summary_path}")


if __name__ == "__main__":
    main()
