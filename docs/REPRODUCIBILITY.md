# Reproducibility

Run the commands from the repository root.

<a id="supported-claims"></a>

## Experiment requirements

| Task | What it uses |
|---|---|
| Fit a new point cloud | Use a 3D CSV or NPY file, or an NPY array with at least 10 points in more than three dimensions. The 3D trainer estimates the score from Gaussian-weighted nearest neighbors. |
| Inspect saved 3D results | Fetch the checkpoints and meshes with Git LFS. |
| Re-evaluate all 27 saved 3D results | Run `git lfs pull` for the 54 bundled inputs, verify their SHA-256 hashes and use `--asset-root .`. |
| Run the six analytic high-dimensional configurations | Run the included data generation, training, reconstruction and evaluation scripts on a CUDA server. |
| Retrain the selected 3D checkpoints exactly | This requires the original dense score caches or score-support samples, which are unavailable in the release. |

## Validation profiles

`tools/validate_release.py` uses only the Python standard library.

```bash
# Source code and configurations.
python tools/validate_release.py --profile source

# Source plus retained checkpoints and meshes.
python tools/validate_release.py --profile results

# Retained results plus all bundled 3D evaluation inputs.
python tools/validate_release.py \
  --profile lowdim-evaluation \
  --asset-root .

# Generated analytic high-dimensional arrays.
python tools/validate_release.py --profile highdim-data

# Complete low- and high-dimensional paper inputs.
python tools/validate_release.py \
  --profile paper \
  --asset-root .
```

The low-dimensional profile checks file size and SHA-256 against
`example/lowdim/evaluation_assets.json`.

## Analytic high-dimensional benchmark

Preview the 6D example or run all six configurations.

```bash
python tools/reproduce_highdim.py \
  --examples example_6d \
  --dry-run

python tools/reproduce_highdim.py \
  --examples all \
  --output-root runs/paper_highdim \
  --device cuda
```

The driver saves arrays beside each configuration and run outputs under
`--output-root`. It reuses completed stages. Select stages with `--stages`
(`generate`, `train`, `reconstruct`, `evaluate`).

The six saved summaries match Table 4 of the manuscript. An independent
check requires either the original checkpoints and reconstructed point sets
(which are unavailable in the download) or a new training and reconstruction
run using the commands above.

## Retained three-dimensional benchmark

Fetch the checkpoints, meshes and 54 evaluation inputs.

```bash
git lfs pull
python tools/validate_release.py --profile results
```

If the results come in a separate ZIP archive, the installer checks each
file's size and SHA-256 against the archive manifest before installing it.

```bash
python tools/install_paper_results.py \
  --archive /path/to/score-guided-reconstruction-results.zip
```

For the bundled [datasets](DATA_LAYOUT.md), use `--asset-root .`. The
batch evaluator updates `result/evaluation.json` and the evaluation fields
in `result/summary.json` for each example.

```bash
python tools/validate_release.py \
  --profile lowdim-evaluation \
  --asset-root .

python 03_evaluation/evaluate_lowdim_benchmark.py \
  --asset-root .
```

The [3D comparison](../example/lowdim/summary/unified_bbox10/table.md)
uses meshes from Score-Guided Reconstruction (SGR) and an external
[Diffusing Winding Gradients (DWG)](https://dwgtech.github.io/) implementation.
To rebuild it, each extraction root must contain a directory per dataset
with the mesh and a `DONE.json` record marked `"status": "ok"`.

For SGR, the batch extractor writes the mesh, `stats.json` and `DONE.json`.
For DWG, record `parameters.bbox_pad_ratio` as `0.10` and supply
`input_transform.dwg_scale_raw` and `input_transform.dwg_center_raw`.
The evaluator maps DWG vertices back to input coordinates by multiplying
by the scale and adding the center.

```bash
python 03_evaluation/evaluate_lowdim_comparison.py \
  --asset-root . \
  --sgr-extraction-root /path/to/sgr_bbox10_runs \
  --dwg-extraction-root /path/to/dwg_bbox10_runs \
  --output-dir runs/lowdim_unified_bbox10
```

To extract meshes from all 27 saved SGR checkpoints, run the batch extractor.

```bash
python 01_lowdim_sgr/code/reconstruct_lowdim_benchmark.py \
  --asset-root . \
  --output-root runs/sgr_benchmark \
  --gpus 0
```

The extractor uses one GPU by default. Pass a comma-separated list to
`--gpus` to process independent datasets concurrently on those devices.

## Evaluation protocol

The 3D benchmark independently samples one million points per mesh, weighted
by face area. It estimates root mean square error (RMSE) from each reference
sample to its nearest reconstruction sample. Squared Chamfer distance uses
both directions. A connected component counts as a ghost when its median
vertex distance to the input cloud exceeds three times the median
eighth-nearest-neighbor spacing of the full input cloud.

The high-dimensional benchmark uses 100,000 input projections and 250,000
retained reconstruction points. A reconstructed point is classified as a
ghost when its reference distance is strictly greater than three times the
median eighth-nearest-neighbor spacing of the configured reference sample.

All distances use the saved mean/max-radius training normalization. Evaluation
fails when a required projection does not converge or when checkpoint metadata
does not match the selected configuration.

<a id="exact-3d-retraining-boundary"></a>

## Score caches for 3D retraining

The selected 3D checkpoints used dense external score support. Their metadata
records cache version 2. The 54-file evaluation manifest covers the inputs for
re-evaluation and excludes those caches. Exact retraining requires the original
dense support and a trainer that reads its cache format.

For a new run, `main.py` accepts version-4 input-cloud caches and checks their
normalization and sampling settings. Pass the cache path with `--score-cache-pt`.

```bash
python 01_lowdim_sgr/code/main.py \
  --point-cloud /path/to/points.csv \
  --score-cache-pt /path/to/input_cloud_v4_cache.pt \
  --output-dir runs/example_3d_cached \
  --iterations 100000 \
  --lambda-global 1 \
  --seed 20260724 \
  --device cuda
```

The sampling rule `clamped_gaussian` uses `r = max(2.5*sigma + sigma*xi, 0)`.
Older checkpoints call it `gaussian_abs`. Version-4 readers accept the older
name only if `local_radius_negative_policy = clamp_zero` and the other sampling
checks pass. For the formulas and the numerical checks against the manuscript,
see [PAPER_ALIGNMENT.md](PAPER_ALIGNMENT.md).

## Run records

For each benchmark run, keep the generated data metadata, stage logs,
`main_state.json`, `main_output.json`, checkpoints, reconstruction metadata and
evaluation outputs. Also record the Linux distribution, Python and package
versions, GPU model, NVIDIA driver and CUDA runtime. Results can vary across
environments even with fixed seeds.
