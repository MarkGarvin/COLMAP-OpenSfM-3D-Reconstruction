"""
adapt_existing_runs.py - make runs from the original run_colmap.py / run_opensfm.py
readable by the evaluation scripts on the FrontEndMasking branch.

Those scripts only find runs that contain run_info.json and metrics.json, and
read COLMAP cameras from a text model (sparse_txt/). Runs made by the original
scripts have a summary.txt instead. This script reads each summary.txt and writes:

    run_info.json   tool, frontend, structure, set_label, repeat, status, ...
    metrics.json    registration, models, points, track length, reprojection
                    error, dense points, total time
    sparse_txt/     COLMAP runs only: the largest sparse model as text
                    (cameras.txt, images.txt, points3D.txt) via model_converter

It also (optionally) builds a dataset tree in the layout measure_overlap.py
expects: <eval-datasets>/<structure>/<set_label>/images.

Run folders are recognised by their names, e.g.
    datasets_aai_50sub_colmap_20261212-142019      -> structure aai,    set 50pct, colmap
    datasets_church_80overlap_opensfm_20261212-...  -> structure church, set 80pct, opensfm
Anything else (berlin tests, etc.) is skipped. Existing run_info.json files are
left alone unless --force is given.

Usage (Windows PowerShell, from the repo root):
    python evaluation/adapt_existing_runs.py --runs "$HOME\\Project-Data\\runs"
    python evaluation/adapt_existing_runs.py --runs "$HOME\\Project-Data\\runs" `
        --datasets "$HOME\\Project-Data\\datasets" --eval-datasets "$HOME\\Project-Data\\eval_datasets"
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

NAME_RE = re.compile(r"^datasets_(?P<structure>[a-z0-9]+)_(?P<set>[a-z0-9]+)_(?P<tool>colmap|opensfm)_\d{8}-\d{6}$")
DEFAULT_COLMAP = Path.home() / "Downloads" / "colmap-x64-windows-cuda" / "COLMAP.bat"
IMG_EXT = {".jpg", ".jpeg", ".png"}


def set_label_from(raw):
    """'50sub' -> '50pct', '80overlap' -> '80pct'."""
    m = re.match(r"(\d+)", raw)
    return f"{m.group(1)}pct" if m else raw


def num(pattern, text, cast=float):
    m = re.search(pattern, text, re.MULTILINE)
    return cast(m.group(1)) if m else None


def total_time(text):
    return round(sum(float(t) for t in re.findall(r"^TIME\s+\S+\s+([\d.]+)\s+s", text, re.MULTILINE)), 1)


def parse_colmap(text):
    models = [int(n) for n in re.findall(r"^\s+model \S+: (\d+) registered images", text, re.MULTILINE)]
    reg = num(r"^Registration:\s+(\d+)\s*/", text, int)
    n_input = num(r"^Input images:\s+(\d+)", text, int)
    m = {
        "n_input": n_input,
        "registered": reg,
        "registration_rate": (reg / n_input) if reg is not None and n_input else None,
        "n_models": len(models) if models else num(r"^Sparse models found:\s+(\d+)", text, int),
        "share_in_largest": (max(models) / sum(models)) if models and sum(models) else None,
        "sparse_points": num(r"^\s+Points:\s+(\d+)", text, int),
        "observations": num(r"^\s+Observations:\s+(\d+)", text, int),
        "mean_track_length": num(r"^\s+Mean track length:\s+([\d.]+)", text),
        "reprojection_error_px_mean": num(r"^\s+Mean reprojection error:\s+([\d.]+)", text),
        "dense_points": num(r"^Dense fused\.ply:\s+(\d+)", text, int),
        "total_time_s": total_time(text),
    }
    largest = num(r"^Largest model:\s+(.+?)\s*$", text, str)
    return m, largest


def parse_opensfm(text):
    models = [int(n) for n in re.findall(r"^\s+model \d+: (\d+) registered images", text, re.MULTILINE)]
    reg = num(r"^Registration:\s+(\d+)\s*/", text, int)
    n_input = num(r"^Input images:\s+(\d+)", text, int)
    return {
        "n_input": n_input,
        "registered": reg,
        "registration_rate": (reg / n_input) if reg is not None and n_input else None,
        "n_models": num(r"^Sparse models:\s+(\d+)", text, int),
        "share_in_largest": (max(models) / sum(models)) if models and sum(models) else None,
        "sparse_points": num(r"^Sparse points:\s+(\d+)", text, int),
        "observations": num(r"^Observations:\s+(\d+)", text, int),
        "mean_track_length": num(r"mean track length ([\d.]+)", text),
        "reprojection_error_px_mean": num(r"^Reprojection error \(pixels\):\s+mean ([\d.]+)", text),
        "dense_points": num(r"^Dense merged:\s+(\d+)", text, int),
        "total_time_s": total_time(text),
    }


def image_names(ws):
    f = ws / "inputs_sha256.txt"
    if f.exists():
        return [line.split("  ", 1)[1].strip() for line in f.read_text(encoding="utf-8").splitlines() if "  " in line]
    img = ws / "images"
    return sorted(p.name for p in img.iterdir() if p.suffix.lower() in IMG_EXT) if img.is_dir() else []


def convert_to_text(colmap, model_dir, out_dir):
    out_dir.mkdir(exist_ok=True)
    p = subprocess.run([str(colmap), "model_converter", "--input_path", str(model_dir),
                        "--output_path", str(out_dir), "--output_type", "TXT"],
                       capture_output=True, text=True, errors="replace")
    return p.returncode == 0 and (out_dir / "images.txt").exists()


def build_eval_datasets(datasets, eval_root, seen):
    """Copy each used photo set into <eval_root>/<structure>/<set_label>/images."""
    for (structure, raw_set) in sorted(seen):
        src = datasets / f"{structure}_{raw_set}"
        dst = eval_root / structure / set_label_from(raw_set) / "images"
        if not src.is_dir():
            print(f"  (no dataset folder {src}, skipped)")
            continue
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for p in sorted(src.iterdir()):
            if p.suffix.lower() in IMG_EXT and not (dst / p.name).exists():
                shutil.copy2(p, dst / p.name)
                n += 1
        print(f"  {structure}/{set_label_from(raw_set)}: {len(list(dst.iterdir()))} images ({n} copied)")


def main():
    ap = argparse.ArgumentParser(description="Add run_info.json / metrics.json to runs made by the original scripts.")
    ap.add_argument("--runs", required=True, help="folder that contains the run folders")
    ap.add_argument("--colmap", default=str(DEFAULT_COLMAP), help="COLMAP.bat (for the text model export)")
    ap.add_argument("--datasets", default=None, help="original datasets folder (aai_50sub, ...)")
    ap.add_argument("--eval-datasets", default=None, help="where to build <structure>/<set>/images for measure_overlap.py")
    ap.add_argument("--force", action="store_true", help="rewrite run_info.json / metrics.json if they exist")
    a = ap.parse_args()

    runs_root = Path(a.runs)
    colmap = Path(a.colmap)
    seen, done, skipped = set(), 0, []
    for ws in sorted(d for d in runs_root.iterdir() if d.is_dir()):
        m = NAME_RE.match(ws.name)
        summary = ws / "summary.txt"
        if not m or not summary.exists():
            skipped.append(ws.name)
            continue
        structure, raw_set, tool = m.group("structure"), m.group("set"), m.group("tool")
        seen.add((structure, raw_set))
        if (ws / "run_info.json").exists() and not a.force:
            print(f"skip {ws.name} (already adapted)")
            continue
        text = summary.read_text(encoding="utf-8", errors="replace")
        info = {"tool": tool, "frontend": "sift" if tool == "colmap" else "hahog", "masks": False,
                "mapper": "incremental", "structure": structure, "set_label": set_label_from(raw_set),
                "repeat": 0, "images": image_names(ws), "adapted_from": "summary.txt"}

        if tool == "colmap":
            metrics, largest = parse_colmap(text)
            info["dense_cloud"] = "dense/fused.ply"
            info["sparse_txt"] = "sparse_txt"
            if largest and Path(largest).is_dir():
                if not (ws / "sparse_txt" / "images.txt").exists():
                    ok = colmap.exists() and convert_to_text(colmap, Path(largest), ws / "sparse_txt")
                    if not ok:
                        print(f"  WARNING {ws.name}: could not write sparse_txt (is COLMAP.bat at {colmap}?)")
        else:
            metrics = parse_opensfm(text)
            info["dense_cloud"] = "undistorted/depthmaps/merged.ply"

        if not metrics.get("registered"):
            info["status"] = "no_model"
        elif metrics.get("dense_points") is None:
            info["status"] = "incomplete"   # summary has no dense line: the run probably stopped early
        else:
            info["status"] = "ok"

        (ws / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (ws / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        done += 1
        print(f"{ws.name}: {structure}/{info['set_label']}/{tool}  status={info['status']}  "
              f"reg={metrics.get('registered')}/{metrics.get('n_input')}  "
              f"reproj={metrics.get('reprojection_error_px_mean')}  dense={metrics.get('dense_points')}")

    print(f"\nAdapted {done} runs. Skipped (not an experiment run): {', '.join(skipped) or 'none'}")
    if a.datasets and a.eval_datasets:
        print("\nBuilding dataset tree for measure_overlap.py:")
        build_eval_datasets(Path(a.datasets), Path(a.eval_datasets), seen)


if __name__ == "__main__":
    sys.exit(main())
