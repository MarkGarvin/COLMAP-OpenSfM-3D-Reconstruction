"""
run_opensfm.py - one controlled OpenSfM v0.5.1 experiment, written in Python.

OpenSfM runs inside the Docker image opensfm-cpu (CPU depth maps), so Docker
Desktop must be running. This script copies the photos, writes a clean
config.yaml, runs every OpenSfM step with timing, builds a Poisson mesh with
COLMAP's mesher (same mesher as the COLMAP runs), and calculates the metrics
with opensfm_stats.py (which must be in the same folder as this script).

Easiest: edit IMAGE_FOLDER below and press VS Code's "Run Python File" button.

Or from PowerShell:
    python run_opensfm.py --images <folder of JPGs> --workspace <new empty folder>

Optional:
    --feature-size 2048   longest image side for features      (keep equal to COLMAP)
    --dense-size   1600   longest image side for depth maps    (keep equal to COLMAP)
    --processes    6      parallel CPU processes inside Docker (keep the same for every run)
    --docker-image opensfm-cpu
    --colmap       path to COLMAP.bat (only used for the Poisson mesh)

Outputs in the workspace:
    summary.txt         settings, per-step times, registered images, points, reprojection error
    opensfm_log.txt     full console output
    inputs_sha256.txt   checksums of the input photos
    reconstruction.json, reconstruction.ply       sparse result
    undistorted/depthmaps/merged.ply              dense point cloud
    meshed-poisson.ply                            Poisson mesh
"""
import argparse
import datetime
import hashlib
import os
import platform
import shutil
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
# C:\Users\Garry\Project-Data\runs\  named <photos>_opensfm_<date-time>
OUTPUT_FOLDER = None
# ===========================================================================

IMG_EXT = {".jpg", ".jpeg", ".png"}
DEFAULT_COLMAP = Path.home() / "Downloads" / "colmap-x64-windows-cuda" / "COLMAP.bat"
STEPS = ["extract_metadata", "detect_features", "match_features", "create_tracks",
         "reconstruct", "export_ply", "undistort", "compute_depthmaps"]


class Runner:
    def __init__(self, workspace):
        self.log_path = workspace / "opensfm_log.txt"
        self.summary_path = workspace / "summary.txt"

    def summary(self, text=""):
        print(text, flush=True)
        with open(self.summary_path, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def run(self, name, cmd, timed=True):
        """Run a command, stream and log its output, time it, return exit code and output."""
        print(f"\n=== {name} ===", flush=True)
        lines = []
        t0 = time.time()
        with open(self.log_path, "a", encoding="utf-8") as log:
            log.write(f"\n=== {name} ===\n")
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors="replace")
            for line in p.stdout:
                print(line, end="", flush=True)
                log.write(line)
                lines.append(line)
            p.wait()
        if timed:
            self.summary(f"TIME  {name:<20} {time.time() - t0:9.1f} s   (exit code {p.returncode})")
        return p.returncode, "".join(lines)



def auto_output_folder(images, tool):
    """New, unique results folder, e.g. runs/sign_high_opensfm_20261211-1430."""
    parts = [p for p in Path(images).parts if p.lower() != "images"][-2:]
    name = "_".join(parts).replace(":", "").replace(" ", "-")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path.home() / "Project-Data" / "runs" / f"{name}_opensfm_{stamp}"


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="Run one OpenSfM v0.5.1 experiment in Docker.")
    ap.add_argument("--images", default=None, help="folder containing the photos (default: IMAGE_FOLDER at top of file)")
    ap.add_argument("--workspace", default=None, help="new, empty output folder (default: automatic)")
    ap.add_argument("--feature-size", type=int, default=2048)
    ap.add_argument("--dense-size", type=int, default=1600)
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--docker-image", default="opensfm-cpu")
    ap.add_argument("--colmap", default=str(DEFAULT_COLMAP))
    a = ap.parse_args()

    images = Path(a.images or IMAGE_FOLDER).resolve()
    ws_choice = a.workspace or OUTPUT_FOLDER
    ws = Path(ws_choice).resolve() if ws_choice else auto_output_folder(images, "opensfm")
    script_dir = Path(__file__).resolve().parent
    colmap = Path(a.colmap)

    if not images.is_dir():
        fail(f"Image folder not found: {images}")
    if (ws / "images").exists():
        fail("This workspace already has an images folder. Use a new, empty workspace "
             "so old features/matches are not reused.")
    if not (script_dir / "opensfm_stats.py").exists():
        fail(f"opensfm_stats.py must be in the same folder as this script: {script_dir}")
    if shutil.which("docker") is None:
        fail("Docker command not found. Is Docker Desktop installed?")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        fail("Docker is not running. Open Docker Desktop, wait until the engine is running, then try again.")

    photos = sorted(p for p in images.iterdir() if p.suffix.lower() in IMG_EXT)
    if not photos:
        fail(f"No .jpg/.jpeg/.png files in {images}")

    # ---------- Copy inputs, checksums, config ----------
    (ws / "images").mkdir(parents=True)
    r = Runner(ws)
    with open(ws / "inputs_sha256.txt", "w", encoding="utf-8") as f:
        for p in photos:
            shutil.copy2(p, ws / "images" / p.name)
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest().upper()}  {p.name}\n")

    config = "\n".join([
        f"# Written by run_opensfm.py on {datetime.datetime.now():%Y-%m-%dT%H:%M:%S}",
        f"processes: {a.processes}",
        "feature_type: HAHOG",
        f"feature_process_size: {a.feature_size}",
        "matching_gps_distance: 0",
        "matching_gps_neighbors: 0",
        "matching_time_neighbors: 0",
        "matching_order_neighbors: 0",
        "use_altitude_tag: no",
        "bundle_use_gps: no",
        "bundle_use_gcp: no",
        f"undistorted_image_max_size: {a.dense_size}",
        f"depthmap_resolution: {a.dense_size}",
    ]) + "\n"
    with open(ws / "config.yaml", "w", encoding="utf-8", newline="\n") as f:
        f.write(config)

    image_id = subprocess.run(["docker", "image", "inspect", a.docker_image, "--format", "{{.Id}}"],
                              capture_output=True, text=True).stdout.strip()

    r.summary("OpenSfM experiment summary")
    r.summary(f"Date:            {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    r.summary(f"Computer:        {os.environ.get('COMPUTERNAME', platform.node())}")
    r.summary(f"CPU:             {platform.processor()}")
    r.summary(f"OpenSfM:         v0.5.1, Docker image {a.docker_image} ({image_id}), CPU depth maps")
    r.summary(f"Python:          {sys.version.split()[0]} (runner)")
    r.summary(f"Image folder:    {images}")
    r.summary(f"Input images:    {len(photos)}")
    r.summary(f"Settings:        HAHOG, exhaustive matching, GPS off, FeatureSize = {a.feature_size}, "
              f"DenseSize = {a.dense_size}, processes = {a.processes}")
    r.summary()

    mount = ["-v", f"{ws}:/data"]

    # ---------- OpenSfM pipeline ----------
    for step in STEPS:
        code, _ = r.run(step, ["docker", "run", "--rm", *mount, a.docker_image,
                               "python3", "bin/opensfm", step, "/data"])
        if code != 0:
            fail(f"Step '{step}' failed. See {r.log_path}")

    # ---------- Mesh with COLMAP's Poisson mesher (same as the COLMAP runs) ----------
    merged = ws / "undistorted" / "depthmaps" / "merged.ply"
    if merged.exists() and colmap.exists():
        r.run("poisson_mesher", [str(colmap), "poisson_mesher", "--input_path", str(merged),
                                 "--output_path", str(ws / "meshed-poisson.ply")])
    else:
        r.summary("Mesh skipped (merged.ply or COLMAP.bat not found).")

    # ---------- Metrics ----------
    r.summary()
    _, out = r.run("metrics", ["docker", "run", "--rm", *mount, "-v", f"{script_dir}:/scripts",
                               a.docker_image, "python3", "/scripts/opensfm_stats.py", "/data"],
                   timed=False)
    for line in out.splitlines():
        if "SyntaxWarning" in line or line.strip().startswith("if camera_constraint_type"):
            continue
        r.summary(line)
    r.summary()
    r.summary(f"Done. Summary: {r.summary_path}")


if __name__ == "__main__":
    main()
