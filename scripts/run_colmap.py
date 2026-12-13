"""
run_colmap.py - one controlled COLMAP experiment, written in Python.

It drives COLMAP's command-line tools (the same colmap.exe the GUI uses), so the
NVIDIA GPU is still used for feature extraction, matching and dense stereo.

Easiest: edit IMAGE_FOLDER below and press VS Code's "Run Python File" button.

Or from PowerShell:
    python run_colmap.py --images <folder of JPGs> --workspace <new empty folder>

Front end (the "overlap-robust front end" of the report):
    --frontend sift       baseline: SIFT + brute-force matching (default)
    --frontend aliked     ALIKED features + LightGlue matching (COLMAP 4.x, needs a
                          build with ONNX; the models download on first use)
    --masks <folder>      per-image masks from make_masks.py (use masks/colmap:
                          raw sensor orientation, black = ignore)

Other options:
    --feature-size 2048   longest image side for features      (keep equal to OpenSfM)
    --dense-size   1600   longest image side for dense stereo  (keep equal to OpenSfM)
    --max-features N      cap on features per image (default: COLMAP's default per type)
    --mapper incremental|global   incremental mapper (default) or GLOMAP global mapper
    --seed N              random seed for RANSAC and the mapper (use one per repeat)
    --skip-dense          stop after the sparse model
    --structure, --set-label, --repeat   labels stored in run_info.json for the results table
    --colmap              path to COLMAP.bat

Outputs in the workspace:
    summary.txt         settings, per-step times, registered images, points, reprojection error, file sizes
    run_info.json       settings and labels (read by evaluation/collect_results.py)
    metrics.json        machine-readable metrics for every sparse model
    colmap_log.txt      full COLMAP console output
    inputs_sha256.txt   checksums of the input photos
    sparse/N/           sparse model(s);  sparse_txt/ = largest model as text;  sparse.ply
    dense/fused.ply     dense point cloud
    dense/meshed-poisson.ply, dense/meshed-delaunay.ply
"""
import argparse
import datetime
import hashlib
import json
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
IMAGE_FOLDER = r"C:\Users\Garry\OpenSfM-CPU\data\berlin\images"

# Where the results go. None = make a new folder automatically under
# C:\Users\Garry\Project-Data\runs\  named <photos>_colmap_<date-time>
OUTPUT_FOLDER = None
# ===========================================================================

IMG_EXT = {".jpg", ".jpeg", ".png"}
DEFAULT_COLMAP = Path.home() / "Downloads" / "colmap-x64-windows-cuda" / "COLMAP.bat"

# COLMAP 4.x names for the learned front end (see src/colmap/feature/types.h)
ALIKED_EXTRACTOR = "ALIKED_N16ROT"
ALIKED_MATCHER = "ALIKED_LIGHTGLUE"


class Runner:
    def __init__(self, colmap, workspace):
        self.colmap = str(colmap)
        self.log_path = workspace / "colmap_log.txt"
        self.summary_path = workspace / "summary.txt"
        self.times = {}
        self._help = {}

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

    def help_text(self, command):
        if command not in self._help:
            self._help[command] = self.capture(command, "-h")
        return self._help[command]

    def has_option(self, command, option):
        """True if `colmap <command> -h` lists --<option>."""
        return f"--{option}" in self.help_text(command)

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
        self.times[name] = round(sec, 1)
        self.summary(f"TIME  {name:<20} {sec:9.1f} s   (exit code {p.returncode})")
        return p.returncode


def auto_output_folder(images, tool):
    """New, unique results folder, e.g. runs/sign_high_colmap_20261211-1430."""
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


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def ply_header(path):
    """Vertex and face counts from a PLY header, or None if the file is missing."""
    if not path.exists():
        return None
    with open(path, "rb") as f:
        header = f.read(4096).decode("ascii", "replace")
    v = re.search(r"element vertex (\d+)", header)
    fc = re.search(r"element face (\d+)", header)
    return {"vertices": int(v.group(1)) if v else None,
            "faces": int(fc.group(1)) if fc else None,
            "mb": round(path.stat().st_size / 1e6, 2)}


def ply_counts(path):
    h = ply_header(path)
    if h is None:
        return "missing"
    txt = f"{h['vertices']} points/vertices" if h["vertices"] is not None else "vertex count unknown"
    if h["faces"] is not None:
        txt += f", {h['faces']} faces"
    return f"{txt}, {h['mb']:.2f} MB"


def parse_model_analyzer(text):
    """Numbers printed by `colmap model_analyzer` (COLMAP 4.x wording)."""
    def num(pattern, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None
    registered = num(r"Registered images:\s*(\d+)", int)
    if registered is None:
        registered = num(r"\bImages:\s*(\d+)", int) or 0
    return {
        "registered_images": registered,
        "points": num(r"Points:\s*(\d+)", int),
        "observations": num(r"Observations:\s*(\d+)", int),
        "mean_track_length": num(r"Mean track length:\s*([\d.]+)"),
        "mean_observations_per_image": num(r"Mean observations per image:\s*([\d.]+)"),
        "mean_reprojection_error_px": num(r"Mean reprojection error:\s*([\d.]+)"),
    }


def main():
    ap = argparse.ArgumentParser(description="Run one COLMAP experiment.")
    ap.add_argument("--images", default=None, help="folder containing the photos (default: IMAGE_FOLDER at top of file)")
    ap.add_argument("--workspace", default=None, help="new, empty output folder (default: automatic)")
    ap.add_argument("--feature-size", type=int, default=2048)
    ap.add_argument("--dense-size", type=int, default=1600)
    ap.add_argument("--frontend", choices=["sift", "aliked"], default="sift")
    ap.add_argument("--masks", default=None, help="mask folder (masks/colmap from make_masks.py)")
    ap.add_argument("--max-features", type=int, default=None)
    ap.add_argument("--mapper", choices=["incremental", "global"], default="incremental")
    ap.add_argument("--seed", type=int, default=None, help="random seed (default: COLMAP's, -1)")
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--structure", default=None)
    ap.add_argument("--set-label", default=None)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--colmap", default=str(DEFAULT_COLMAP))
    a = ap.parse_args()

    colmap = Path(a.colmap).resolve()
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
    masks = Path(a.masks).resolve() if a.masks else None
    if masks is not None:
        if not masks.is_dir():
            fail(f"Mask folder not found: {masks}")
        missing = [p.name for p in photos if not (masks / (p.name + ".png")).exists()]
        if missing:
            fail(f"{len(missing)} images have no mask in {masks}, e.g. {missing[0]}.png")

    guess_structure, guess_set = default_labels(images)
    structure = a.structure or guess_structure
    set_label = a.set_label or guess_set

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
    r.summary(f"Labels:          structure = {structure}, set = {set_label}, repeat = {a.repeat}")
    r.summary(f"Settings:        frontend = {a.frontend}, masks = {masks or 'none'}, mapper = {a.mapper}, "
              f"seed = {a.seed if a.seed is not None else 'default'}, single camera = yes, exhaustive matching, "
              f"FeatureSize = {a.feature_size}, DenseSize = {a.dense_size}, geometric consistency = yes")
    r.summary()

    with open(ws / "inputs_sha256.txt", "w", encoding="utf-8") as f:
        for p in photos:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest().upper()}  {p.name}\n")

    run_info = {
        "tool": "colmap",
        "structure": structure,
        "set_label": set_label,
        "repeat": a.repeat,
        "frontend": a.frontend,
        "masks": bool(masks),
        "mapper": a.mapper,
        "seed": a.seed,
        "feature_size": a.feature_size,
        "dense_size": a.dense_size,
        "max_features": a.max_features,
        "image_folder": str(images),
        "images": [p.name for p in photos],
        "date": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        "colmap_version": version,
        "sparse_txt": "sparse_txt",
        "status": "running",
    }

    # ---------- 1. Features ----------
    extract = ["feature_extractor", "--database_path", str(db), "--image_path", str(images),
               "--ImageReader.single_camera", "1"]
    m = re.search(r"--([A-Za-z]+)\.max_image_size", r.help_text("feature_extractor"))
    if m:
        extract += [f"--{m.group(1)}.max_image_size", str(a.feature_size)]
    else:
        r.summary("WARNING: max_image_size option not found; COLMAP default feature resolution used.")
    if masks is not None:
        extract += ["--ImageReader.mask_path", str(masks)]

    match_cmd = ["exhaustive_matcher", "--database_path", str(db)]
    if a.frontend == "aliked":
        if not (r.has_option("feature_extractor", "FeatureExtraction.type")
                and r.has_option("feature_extractor", "AlikedExtraction.max_num_features")):
            fail("This COLMAP build has no ALIKED options (needs COLMAP 4.x built with ONNX). "
                 "Run `colmap feature_extractor -h` to check.")
        extract += ["--FeatureExtraction.type", ALIKED_EXTRACTOR]
        match_cmd += ["--FeatureMatching.type", ALIKED_MATCHER]
        if a.max_features:
            extract += ["--AlikedExtraction.max_num_features", str(a.max_features)]
    elif a.max_features:
        extract += ["--SiftExtraction.max_num_features", str(a.max_features)]

    if a.seed is not None and r.has_option("exhaustive_matcher", "TwoViewGeometry.random_seed"):
        match_cmd += ["--TwoViewGeometry.random_seed", str(a.seed)]

    if r.step("feature_extractor", *extract):
        fail("Feature extraction failed. See colmap_log.txt")

    # ---------- 2. Matching ----------
    if r.step("exhaustive_matcher", *match_cmd):
        fail("Matching failed. See colmap_log.txt")

    # ---------- 3. Sparse ----------
    sparse.mkdir(exist_ok=True)
    if a.mapper == "incremental":
        mapper_cmd = ["mapper", "--database_path", str(db), "--image_path", str(images),
                      "--output_path", str(sparse)]
        if a.seed is not None:
            mapper_cmd += ["--Mapper.random_seed", str(a.seed)]
        name = "mapper"
    else:
        mapper_cmd = ["global_mapper", "--database_path", str(db), "--image_path", str(images),
                      "--output_path", str(sparse)]
        if a.seed is not None and r.has_option("global_mapper", "GlobalMapper.random_seed"):
            mapper_cmd += ["--GlobalMapper.random_seed", str(a.seed)]
        name = "global_mapper"
    mapper_exit = r.step(name, *mapper_cmd)
    if mapper_exit:
        r.summary(f"WARNING: {name} exited with code {mapper_exit}; checking for models anyway.")

    models = sorted((d for d in sparse.iterdir() if d.is_dir()), key=lambda d: d.name)
    if not models:
        # A legitimate outcome at low overlap: record it so it shows up in the results.
        write_json(ws / "metrics.json", {
            "tool": "colmap", "n_input": len(photos), "n_models": 0, "models": [],
            "registered": 0, "registration_rate": 0.0, "share_in_largest": None,
            "times_s": r.times, "total_time_s": round(sum(r.times.values()), 1)})
        write_json(ws / "run_info.json", dict(run_info, status="no_model", mapper_exit=mapper_exit,
                                              dense_cloud=None))
        r.summary("Sparse reconstruction produced no model (too few matching photos?). Recorded as status no_model.")
        sys.exit(2)

    r.summary()
    r.summary(f"Sparse models found: {len(models)}")
    model_stats = []
    best, best_reg, best_out = None, -1, ""
    for mdl in models:
        out = r.capture("model_analyzer", "--path", str(mdl))
        st = parse_model_analyzer(out)
        st["name"] = mdl.name
        model_stats.append(st)
        reg = st["registered_images"]
        r.summary(f"  model {mdl.name}: {reg} registered images, {st['points']} points")
        if reg > best_reg:
            best, best_reg, best_out = mdl, reg, out

    n_in_models = sum(s["registered_images"] for s in model_stats)
    r.summary(f"Largest model:   {best}")
    r.summary(f"Registration:    {best_reg} / {len(photos)} images = {100 * best_reg / len(photos):.1f} %")
    r.summary(f"Images in any model: {n_in_models}; share of those in the largest: "
              f"{100 * best_reg / max(n_in_models, 1):.1f} %")
    r.summary("model_analyzer output for largest model:")
    keys = re.compile(r"Cameras|Images|Registered|Points|Observations|track length|per image|reprojection")
    for line in best_out.splitlines():
        if keys.search(line):
            r.summary("  " + re.sub(r"^.*\]\s*", "", line))
    r.summary()

    sparse_ply = ws / "sparse.ply"
    r.step("model_converter", "model_converter", "--input_path", str(best),
           "--output_path", str(sparse_ply), "--output_type", "PLY")
    sparse_txt = ws / "sparse_txt"
    sparse_txt.mkdir(exist_ok=True)
    r.step("model_converter_txt", "model_converter", "--input_path", str(best),
           "--output_path", str(sparse_txt), "--output_type", "TXT")

    # ---------- 4. Dense ----------
    fused = dense / "fused.ply"
    poisson, delaunay = dense / "meshed-poisson.ply", dense / "meshed-delaunay.ply"
    if not a.skip_dense:
        if r.step("image_undistorter", "image_undistorter", "--image_path", str(images),
                  "--input_path", str(best), "--output_path", str(dense),
                  "--output_type", "COLMAP", "--max_image_size", str(a.dense_size)):
            fail("Undistortion failed. See colmap_log.txt")
        if r.step("patch_match_stereo", "patch_match_stereo", "--workspace_path", str(dense),
                  "--workspace_format", "COLMAP", "--PatchMatchStereo.geom_consistency", "true"):
            fail("PatchMatch stereo failed. See colmap_log.txt")
        if r.step("stereo_fusion", "stereo_fusion", "--workspace_path", str(dense),
                  "--workspace_format", "COLMAP", "--input_type", "geometric", "--output_path", str(fused)):
            fail("Stereo fusion failed. See colmap_log.txt")

        # ---------- 5. Meshes (a failure here does not stop the run) ----------
        r.step("poisson_mesher", "poisson_mesher", "--input_path", str(fused), "--output_path", str(poisson))
        r.step("delaunay_mesher", "delaunay_mesher", "--input_path", str(dense), "--output_path", str(delaunay))

    # ---------- 6. Results ----------
    r.summary()
    r.summary(f"Sparse PLY:      {ply_counts(sparse_ply)}")
    r.summary(f"Dense fused.ply: {ply_counts(fused)}")
    r.summary(f"Poisson mesh:    {ply_counts(poisson)}")
    r.summary(f"Delaunay mesh:   {ply_counts(delaunay)}")

    largest = next(s for s in model_stats if s["name"] == best.name)
    dense_h = ply_header(fused)
    metrics = {
        "tool": "colmap",
        "n_input": len(photos),
        "n_models": len(models),
        "models": model_stats,
        "largest_model": best.name,
        "registered": best_reg,
        "registration_rate": best_reg / len(photos),
        "share_in_largest": best_reg / max(n_in_models, 1),
        "sparse_points": largest["points"],
        "observations": largest["observations"],
        "mean_track_length": largest["mean_track_length"],
        "reprojection_error_px_mean": largest["mean_reprojection_error_px"],
        "dense_points": dense_h["vertices"] if dense_h else None,
        "mesh_vertices": (ply_header(poisson) or {}).get("vertices"),
        "times_s": r.times,
        "total_time_s": round(sum(r.times.values()), 1),
    }
    write_json(ws / "metrics.json", metrics)
    write_json(ws / "run_info.json", dict(run_info, status="ok",
                                          dense_cloud="dense/fused.ply" if dense_h else None))
    r.summary()
    r.summary(f"Done. Summary: {r.summary_path}")


if __name__ == "__main__":
    main()
