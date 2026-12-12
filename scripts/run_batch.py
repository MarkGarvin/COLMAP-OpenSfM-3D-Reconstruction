"""
run_batch.py - run every structure x overlap set x configuration x repeat.

Expected dataset layout (what subsample.py makes):
    <datasets>/<structure>/<set>/images/*.jpg        e.g. datasets/building_1/k3/images
Masks (what make_masks.py makes, once per structure on the densest set; subsets
share file names, so one mask folder serves every set):
    <masks>/<structure>/colmap/*.png  and  <masks>/<structure>/opensfm/*.png

Configurations are written tool:frontend[+masks], for example
    colmap:sift  colmap:aliked+masks  opensfm:hahog  opensfm:sift  opensfm:learned+masks

Usage:
    python run_batch.py --datasets D:\\data --runs D:\\runs --masks D:\\masks
        --configs colmap:sift colmap:aliked+masks opensfm:hahog opensfm:learned+masks
        --repeats 3

Each run goes to <runs>/<structure>/<set>/<tool>-<frontend>[-masks]-r<repeat>.
A run whose run_info.json already exists is skipped, so the batch can be stopped
and restarted. COLMAP repeats use seed = repeat number. OpenSfM v0.5.1 has no
seed option, so its repeats differ only through RANSAC's own randomness.
Learned features for OpenSfM are computed once per set and cached in
<runs>/_learned/<structure>/<set>[-masks].
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = {"colmap": {"sift", "aliked"}, "opensfm": {"hahog", "sift", "akaze", "orb", "learned"}}


def parse_config(text):
    tool, _, rest = text.partition(":")
    frontend, _, extra = rest.partition("+")
    if tool not in TOOLS or frontend not in TOOLS[tool] or extra not in ("", "masks"):
        sys.exit(f"Bad configuration '{text}'. Use tool:frontend[+masks], e.g. colmap:aliked+masks")
    return tool, frontend, extra == "masks"


def run(cmd):
    print("\n>>> " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd]).returncode


def main():
    ap = argparse.ArgumentParser(description="Run the full experiment grid.")
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--masks", default=None)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--structures", nargs="*", default=None, help="only these structures")
    ap.add_argument("--sets", nargs="*", default=None, help="only these sets, e.g. k1 k3")
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--feature-size", type=int, default=2048)
    ap.add_argument("--dense-size", type=int, default=1600)
    ap.add_argument("--colmap", default=None)
    ap.add_argument("--docker-image", default=None)
    a = ap.parse_args()

    configs = [parse_config(c) for c in a.configs]
    datasets, runs = Path(a.datasets), Path(a.runs)
    masks_root = Path(a.masks) if a.masks else None
    if any(m for _, _, m in configs) and masks_root is None:
        sys.exit("A +masks configuration needs --masks")

    jobs = []
    for sdir in sorted(d for d in datasets.iterdir() if d.is_dir()):
        if a.structures and sdir.name not in a.structures:
            continue
        for setdir in sorted(d for d in sdir.iterdir() if (d / "images").is_dir()):
            if a.sets and setdir.name not in a.sets:
                continue
            for tool, frontend, use_masks in configs:
                for rep in range(a.repeats):
                    jobs.append((sdir.name, setdir.name, setdir / "images", tool, frontend, use_masks, rep))
    print(f"{len(jobs)} runs planned")

    failures = []
    for structure, set_label, images, tool, frontend, use_masks, rep in jobs:
        tag = f"{tool}-{frontend}{'-masks' if use_masks else ''}-r{rep}"
        ws = runs / structure / set_label / tag
        if (ws / "run_info.json").exists():
            print(f"skip {structure}/{set_label}/{tag} (done)")
            continue
        if ws.exists():
            n = 1
            while ws.with_name(f"{ws.name}_interrupted{n}").exists():
                n += 1
            ws.rename(ws.with_name(f"{ws.name}_interrupted{n}"))
            print(f"Moved an interrupted run aside: {ws.name}_interrupted{n}")
        common = ["--images", images, "--workspace", ws, "--structure", structure,
                  "--set-label", set_label, "--repeat", rep,
                  "--feature-size", a.feature_size, "--dense-size", a.dense_size]
        if a.skip_dense:
            common.append("--skip-dense")
        if a.colmap:
            common += ["--colmap", a.colmap]
        mask_dir = masks_root / structure / ("colmap" if tool == "colmap" or frontend == "learned" else "opensfm") \
            if use_masks else None

        if tool == "colmap":
            cmd = [sys.executable, HERE / "run_colmap.py", *common, "--frontend", frontend, "--seed", rep]
            if mask_dir:
                cmd += ["--masks", mask_dir]
        else:
            cmd = [sys.executable, HERE / "run_opensfm.py", *common, "--frontend", frontend]
            if a.docker_image:
                cmd += ["--docker-image", a.docker_image]
            if frontend == "learned":
                cache = runs / "_learned" / structure / (set_label + ("-masks" if use_masks else ""))
                if not (cache / "matches.npz").exists():
                    lf = [sys.executable, HERE / "learned_features.py", "--images", images, "--out", cache,
                          "--feature-size", a.feature_size]
                    if mask_dir:
                        lf += ["--masks", mask_dir]
                    if run(lf) != 0:
                        failures.append(f"{structure}/{set_label}/{tag} (learned features)")
                        continue
                cmd += ["--learned", cache]
            elif mask_dir:
                cmd += ["--masks", mask_dir]

        code = run(cmd)
        if code == 2 and (ws / "run_info.json").exists():
            print(f"{structure}/{set_label}/{tag}: no model (recorded as a result)")
        elif code != 0:
            failures.append(f"{structure}/{set_label}/{tag}")

    print("\nBatch finished.")
    if failures:
        print(f"{len(failures)} runs failed:")
        for f in failures:
            print("  " + f)


if __name__ == "__main__":
    main()
