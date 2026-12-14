# COLMAP vs OpenSfM for Handheld 3D Reconstruction of Buildings

**Effects of Image Spacing and Semantic Masking**
Prathyush Ravula and Mark Garvin Jeyaraj, Northeastern University, CS 5330, Fall 2026.

We compare COLMAP and OpenSfM on three campus buildings (AAI, the Church and
West Village C), each photographed with a phone along one walk, at two image
spacings: the full capture and a sparse subset of the same walk, chosen by
measuring overlap from the images. As our method we add semantic masks (sky,
vegetation, people, vehicles) in front of both pipelines. Everything is
evaluated without ground truth, in a common unit (the camera-path span).

Photos and 3D models are not in this repository (tens of GB).

## Repository layout

```
scripts/
  run_colmap.py, run_opensfm.py, opensfm_stats.py   full-capture baseline runs
  frontend/
    run_colmap.py, run_opensfm.py, opensfm_stats.py sparse-subset runs, with and without masks
    make_masks.py                                   semantic masks (SegFormer-B2, ADE20K)
  make_previews.py                                  light copies of dense clouds for MeshLab
evaluation/
  measure_overlap.py      overlap between consecutive photos (SIFT + homography)
  find_spacing.py         overlap for every k-th-image subset; picks sparse subsets
  adapt_existing_runs.py  run_info.json / metrics.json for the baseline runs
  fill_missing_metrics.py metrics.json for OpenSfM runs that lack it
  relative_scale.py       common unit: span of the reference camera path
  evaluate_poses.py       camera agreement with the reference run
  evaluate_clouds.py      precision, recall, F-score, cloud distance, plane RMS
  collect_results.py      one table with every run
  make_figures.py         figures and LaTeX table
  compare_frontend.py     baseline vs masked comparison (table + figure)
  sfm_common.py           shared readers and geometry
results/                  final CSVs, figures and LaTeX tables used in the report
```

## Software

COLMAP 4.2.1 (CUDA, Windows), OpenSfM v0.5.1 (Docker image `opensfm-cpu`),
Python 3.12 with the packages in `requirements.txt` (NumPy, OpenCV, Open3D,
Matplotlib; PyTorch and Hugging Face `transformers` for the masks). Tested on an
RTX 4060 Laptop GPU (8 GB). MeshLab was used to view the models.

## Demo (5–10 minutes)

`demo.py` runs the whole method on five consecutive photos of AAI from the sparse subset (`demo/images`):
it measures their overlap, makes the semantic masks, runs COLMAP with and without masks, and prints a
comparison table. Add `--opensfm` to run OpenSfM too (Docker Desktop must be running), and `--dense` for
dense clouds and meshes.

```powershell
python demo.py --images demo\images
python demo.py --images demo\images --opensfm
```

Output goes to `demo_output\<date-time>\`: `overlap.csv`, mask overlays in `masks\preview\`, one folder per run,
and `summary.csv` with registered images, sparse points, track length, reprojection error and run time.

## Reproducing the experiment (PowerShell)

Settings for every run: features and dense stereo at 2400 px, exhaustive
matching, one shared camera; OpenSfM with 8 processes.

```powershell
$P = "$HOME\Project-Data"; $Data = "$P\datasets"; $M = "$P\masks"

# 1. Full-capture baselines (one folder of photos per building)
foreach ($b in 'aai','church','wvc') {
  python scripts\run_colmap.py  --images "$Data\${b}_80overlap" --feature-size 2400 --dense-size 2400
  python scripts\run_opensfm.py --images "$Data\${b}_80overlap" --feature-size 2400 --dense-size 2400 --processes 8
}
python evaluation\adapt_existing_runs.py --runs "$P\runs" --datasets "$Data" --eval-datasets "$P\eval_datasets"

# 2. Sparse subsets: see the overlap of every spacing, then build <building>_sparse
python evaluation\find_spacing.py --datasets "$Data"

# 3. Masks, then sparse runs with and without masks
foreach ($b in 'aai','church','wvc') {
  $s = "${b}_sparse"
  python scripts\frontend\make_masks.py --images "$Data\$s" --out "$M\$s"
  python scripts\frontend\run_colmap.py  --images "$Data\$s" --workspace "$P\runs\sparse\${s}_colmap"  --feature-size 2400 --dense-size 2400 --structure $b --set-label 50pct
  python scripts\frontend\run_opensfm.py --images "$Data\$s" --workspace "$P\runs\sparse\${s}_opensfm" --feature-size 2400 --dense-size 2400 --processes 8 --structure $b --set-label 50pct
  python scripts\frontend\run_colmap.py  --images "$Data\$s" --workspace "$P\runs\sparse\${s}_colmap_masks"  --masks "$M\$s\colmap"  --feature-size 2400 --dense-size 2400 --structure $b --set-label 50pct
  python scripts\frontend\run_opensfm.py --images "$Data\$s" --workspace "$P\runs\sparse\${s}_opensfm_masks" --masks "$M\$s\opensfm" --feature-size 2400 --dense-size 2400 --processes 8 --structure $b --set-label 50pct
}

# 4. Evaluation (eval_datasets\<building>\{80pct,50pct}\images hold the full and sparse photos)
python evaluation\fill_missing_metrics.py --runs "$P\runs"
python evaluation\measure_overlap.py  --root "$P\eval_datasets"
python evaluation\relative_scale.py   --runs "$P\runs" --out results\relative_scale.csv
python evaluation\evaluate_poses.py   --runs "$P\runs" --out results --reference-set 80pct --accuracy results\relative_scale.csv
python evaluation\evaluate_clouds.py  --runs "$P\runs" --out results --reference-set 80pct --accuracy results\relative_scale.csv
python evaluation\collect_results.py  --runs "$P\runs" --out results --datasets "$P\eval_datasets"
python evaluation\make_figures.py     --results results
python evaluation\compare_frontend.py --results results
```

The full-capture baselines were run with `scripts/`, the sparse and masked
runs with `scripts/frontend/` (a later version of the same drivers with mask
support); both use the same settings.

## Open-source code used

COLMAP, OpenSfM, SegFormer (Hugging Face `transformers`, PyTorch), OpenCV,
Open3D, NumPy, Matplotlib; models were inspected in MeshLab.
