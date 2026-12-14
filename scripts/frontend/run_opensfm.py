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

Front end (the "overlap-robust front end" of the report):
    --frontend hahog      baseline: OpenSfM's default HAHOG features (default)
    --frontend sift|akaze|orb   other built-in OpenSfM detectors (feature ablation;
                          sift gives a like-for-like comparison with COLMAP)
    --frontend learned    ALIKED + LightGlue features and matches made on the host by
                          learned_features.py; pass that output folder with --learned.
                          OpenSfM's detect_features and match_features are skipped.
    --masks <folder>      per-image masks from make_masks.py (use masks/opensfm:
                          upright orientation, black = ignore). For --frontend learned,
                          give the masks to learned_features.py instead.

Other options:
    --feature-size 2048   longest image side for features      (keep equal to COLMAP)
    --dense-size   1600   longest image side for depth maps    (keep equal to COLMAP)
    --processes    6      parallel CPU processes inside Docker (keep the same for every run)
    --skip-dense          stop after the sparse model
    --structure, --set-label, --repeat   labels stored in run_info.json for the results table
    --docker-image opensfm-cpu
    --colmap       path to COLMAP.bat (only used for the Poisson mesh)

Outputs in the workspace:
    summary.txt         settings, per-step times, registered images, points, reprojection error
    run_info.json       settings and labels (read by evaluation/collect_results.py)
    metrics.json        machine-readable metrics (written by opensfm_stats.py)
    opensfm_log.txt     full console output
    inputs_sha256.txt   checksums of the input photos
    reconstruction.json, reconstruction.ply       sparse result
    undistorted/depthmaps/merged.ply              dense point cloud
    meshed-poisson.ply                            Poisson mesh
"""
import argparse
import datetime
import hashlib
import json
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
IMAGE_FOLDER = r"C:\Users\Garry\OpenSfM-CPU\data\berlin\images"

# Where the results go. None = make a new folder automatically under
# C:\Users\Garry\Project-Data\runs\  named <photos>_opensfm_<date-time>
OUTPUT_FOLDER = None
# ===========================================================================

IMG_EXT = {".jpg", ".jpeg", ".png"}
DEFAULT_COLMAP = Path.home() / "Downloads" / "colmap-x64-windows-cuda" / "COLMAP.bat"
BUILTIN_FEATURES = {"hahog": "HAHOG", "sift": "SIFT", "akaze": "AKAZE", "orb": "ORB"}
SPARSE_STEPS = ["extract_metadata", "detect_features", "match_features", "create_tracks",
                "reconstruct", "export_ply"]
DENSE_STEPS = ["undistort", "compute_depthmaps"]


class Runner:
    def __init__(self, workspace):
        self.log_path = workspace / "opensfm_log.txt"
        self.summary_path = workspace / "summary.txt"
        self.times = {}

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
            sec = time.time() - t0
            self.times[name] = round(sec, 1)
            self.summary(f"TIME  {name:<20} {sec:9.1f} s   (exit code {p.returncode})")
        return p.returncode, "".join(lines)


def auto_output_folder(images, tool):
    """New, unique results folder, e.g. runs/sign_high_opensfm_20261211-1430."""
    parts = [p for p in Path(images).parts if p.lower() != "images"][-2:]
    name = "_".join(parts).replace(":", "").replace(" ", "-")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path.home() / "Project-Data" / "runs" / f"{name}_{tool}_{stamp}"


def default_labels(images):
    """Guess structure and set labels from .../<structure>/<set>/images."""
    parts = [p for p in Path(images).parts if p.lower() != "images"]
    structure = parts[-2] if len(parts) >= 2 else "unknown"
    set_label = parts[-1] if parts else "unknown"
    return structure, set_label


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def has_model(ws):
    """True if reconstruction.json holds at least one model with a registered image."""
    path = ws / "reconstruction.json"
    if not path.exists():
        return False
    try:
        with open(path, encoding="utf-8") as f:
            recs = json.load(f)
    except ValueError:
        return False
    return any(len(rec.get("shots", {})) > 0 for rec in recs)


def main():
    ap = argparse.ArgumentParser(description="Run one OpenSfM v0.5.1 experiment in Docker.")
    ap.add_argument("--images", default=None, help="folder containing the photos (default: IMAGE_FOLDER at top of file)")
    ap.add_argument("--workspace", default=None, help="new, empty output folder (default: automatic)")
    ap.add_argument("--feature-size", type=int, default=2048)
    ap.add_argument("--dense-size", type=int, default=1600)
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--frontend", choices=["hahog", "sift", "akaze", "orb", "learned"], default="hahog")
    ap.add_argument("--learned", default=None, help="output folder of learned_features.py (for --frontend learned)")
    ap.add_argument("--masks", default=None, help="mask folder (masks/opensfm from make_masks.py)")
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--structure", default=None)
    ap.add_argument("--set-label", default=None)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--docker-image", default="opensfm-cpu")
    ap.add_argument("--colmap", default=str(DEFAULT_COLMAP))
    a = ap.parse_args()

    images = Path(a.images or IMAGE_FOLDER).resolve()
    ws_choice = a.workspace or OUTPUT_FOLDER
    ws = Path(ws_choice).resolve() if ws_choice else auto_output_folder(images, "opensfm")
    script_dir = Path(__file__).resolve().parent
    colmap = Path(a.colmap).resolve()

    if not images.is_dir():
        fail(f"Image folder not found: {images}")
    if (ws / "images").exists():
        fail("This workspace already has an images folder. Use a new, empty workspace "
             "so old features/matches are not reused.")
    for needed in ["opensfm_stats.py"] + (["opensfm_import_learned.py"] if a.frontend == "learned" else []):
        if not (script_dir / needed).exists():
            fail(f"{needed} must be in the same folder as this script: {script_dir}")
    if shutil.which("docker") is None:
        fail("Docker command not found. Is Docker Desktop installed?")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        fail("Docker is not running. Open Docker Desktop, wait until the engine is running, then try again.")

    photos = sorted(p for p in images.iterdir() if p.suffix.lower() in IMG_EXT)
    if not photos:
        fail(f"No .jpg/.jpeg/.png files in {images}")

    learned = None
    if a.frontend == "learned":
        if not a.learned:
            fail("--frontend learned needs --learned <output folder of learned_features.py>")
        learned = Path(a.learned).resolve()
        if not (learned / "matches.npz").exists():
            fail(f"No matches.npz in {learned}. Run learned_features.py first.")
        missing = [p.name for p in photos if not (learned / "features" / (p.name + ".npz")).exists()]
        if missing:
            fail(f"{len(missing)} images have no learned features, e.g. {missing[0]}")
    masks = Path(a.masks).resolve() if a.masks else None
    if masks is not None:
        if a.frontend == "learned":
            fail("With --frontend learned, pass the masks to learned_features.py, not here.")
        if not masks.is_dir():
            fail(f"Mask folder not found: {masks}")
        missing = [p.name for p in photos if not (masks / (p.name + ".png")).exists()]
        if missing:
            fail(f"{len(missing)} images have no mask in {masks}, e.g. {missing[0]}.png")

    guess_structure, guess_set = default_labels(images)
    structure = a.structure or guess_structure
    set_label = a.set_label or guess_set

    # ---------- Copy inputs, checksums, config ----------
    (ws / "images").mkdir(parents=True)
    r = Runner(ws)
    with open(ws / "inputs_sha256.txt", "w", encoding="utf-8") as f:
        for p in photos:
            shutil.copy2(p, ws / "images" / p.name)
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest().upper()}  {p.name}\n")
    if masks is not None:
        (ws / "masks").mkdir()
        for p in photos:
            shutil.copy2(masks / (p.name + ".png"), ws / "masks" / (p.name + ".png"))
    if learned is not None:
        shutil.copytree(learned, ws / "learned")

    # For learned features the descriptors are float32; feature_type SIFT makes
    # OpenSfM store and load them as float32 (HAHOG would cast them to uint8).
    feature_type = "SIFT" if a.frontend == "learned" else BUILTIN_FEATURES[a.frontend]
    config = "\n".join([
        f"# Written by run_opensfm.py on {datetime.datetime.now():%Y-%m-%dT%H:%M:%S}",
        f"# frontend: {a.frontend}",
        f"processes: {a.processes}",
        f"feature_type: {feature_type}",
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
    r.summary(f"Labels:          structure = {structure}, set = {set_label}, repeat = {a.repeat}")
    r.summary(f"Settings:        frontend = {a.frontend}, masks = {masks or 'none'}, exhaustive matching, "
              f"GPS off, FeatureSize = {a.feature_size}, DenseSize = {a.dense_size}, processes = {a.processes}")
    r.summary()

    mount = ["-v", f"{ws}:/data"]
    scripts_mount = ["-v", f"{script_dir}:/scripts"]

    def opensfm_step(step):
        code, _ = r.run(step, ["docker", "run", "--rm", *mount, a.docker_image,
                               "python3", "bin/opensfm", step, "/data"])
        if code != 0:
            fail(f"Step '{step}' failed. See {r.log_path}")

    # ---------- OpenSfM pipeline ----------
    status = "ok"
    for step in SPARSE_STEPS:
        if learned is not None and step in ("detect_features", "match_features"):
            if step == "detect_features":
                code, _ = r.run("import_learned", ["docker", "run", "--rm", *mount, *scripts_mount,
                                                   a.docker_image, "python3", "/scripts/opensfm_import_learned.py",
                                                   "/data", "/data/learned"])
                if code != 0:
                    fail(f"Importing learned features failed. See {r.log_path}")
            continue
        opensfm_step(step)
        if step == "reconstruct" and not has_model(ws):
            # A legitimate outcome at low overlap: record it so it shows up in the results.
            status = "no_model"
            r.summary("Reconstruction produced no model (too few matching photos?). Recorded as status no_model.")
            break
    if status == "ok" and not a.skip_dense:
        for step in DENSE_STEPS:
            opensfm_step(step)

    # ---------- Mesh with COLMAP's Poisson mesher (same as the COLMAP runs) ----------
    merged = ws / "undistorted" / "depthmaps" / "merged.ply"
    if status == "ok" and not a.skip_dense:
        if merged.exists() and colmap.exists():
            r.run("poisson_mesher", [str(colmap), "poisson_mesher", "--input_path", str(merged),
                                     "--output_path", str(ws / "meshed-poisson.ply")])
        else:
            r.summary("Mesh skipped (merged.ply or COLMAP.bat not found).")

    # ---------- Metrics (opensfm_stats.py also writes metrics.json) ----------
    r.summary()
    _, out = r.run("metrics", ["docker", "run", "--rm", *mount, *scripts_mount,
                               a.docker_image, "python3", "/scripts/opensfm_stats.py", "/data"],
                   timed=False)
    for line in out.splitlines():
        if "SyntaxWarning" in line or line.strip().startswith("if camera_constraint_type"):
            continue
        r.summary(line)

    metrics_path = ws / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)
        metrics["times_s"] = r.times
        metrics["total_time_s"] = round(sum(r.times.values()), 1)
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
    else:
        r.summary("WARNING: metrics.json was not written by opensfm_stats.py")

    run_info = {
        "tool": "opensfm",
        "structure": structure,
        "set_label": set_label,
        "repeat": a.repeat,
        "frontend": a.frontend,
        "masks": bool(masks) or (learned is not None and (learned / "used_masks.txt").exists()),
        "mapper": "incremental",
        "seed": None,
        "feature_size": a.feature_size,
        "dense_size": a.dense_size,
        "processes": a.processes,
        "image_folder": str(images),
        "images": [p.name for p in photos],
        "date": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        "docker_image": f"{a.docker_image} ({image_id})",
        "reconstruction": "reconstruction.json",
        "dense_cloud": "undistorted/depthmaps/merged.ply" if merged.exists() else None,
        "status": status,
    }
    with open(ws / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)
    r.summary()
    r.summary(f"Done. Summary: {r.summary_path}")
    if status != "ok":
        sys.exit(2)


if __name__ == "__main__":
    main()
