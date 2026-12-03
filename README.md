# Score-Guided Reconstruction

Official implementation of *Potential Learning from Diffusion-Model Scores
for Implicit Manifold Reconstruction*.

Score-Guided Reconstruction (SGR) turns an unordered 3D point cloud into a
triangle mesh. In higher dimensions it returns points on a hypersurface of
dimension `D - 1`, where `D` is the number of coordinates per input point.

The score is the gradient of the log density of the Gaussian-smoothed
point cloud. SGR estimates this gradient and uses it to train a network
that assigns a scalar `Phi` to each location. The surface lies where
`Phi = 0`, which is also where the potential `H = Phi^2 / 2` vanishes.

## Get the code and data

Install Git and Git LFS.

```bash
git lfs install
git clone https://github.com/zhangshiliang502-droid/score-guided-reconstruction.git
cd score-guided-reconstruction
git lfs pull
```

Run the remaining commands from the repository root. The full Git LFS download
is about 615 MB (374 MB of evaluation inputs and 241 MB of results).

## Release contents

| Component | Included |
|---|---|
| Method | Training, reconstruction and evaluation source code |
| 3D experiments | 27 configurations and their metrics, with selected checkpoints and meshes in Git LFS |
| High-dimensional experiments | Six analytic definitions, configurations and summaries |
| Paper tables | SGR results and comparisons with [Diffusing Winding Gradients (DWG)](https://dwgtech.github.io/) |
| 3D evaluation inputs | 27 input clouds and 27 reference meshes in `datasets/`, via Git LFS |

Each 3D run had a budget of 100,000 updates. The selected checkpoint may
come from an earlier step, recorded in `result/summary.json`. The saved
meshes can be evaluated directly. Exact retraining requires additional
surface samples used to estimate the score, which the release omits.

## Data access

The [dataset index](datasets/README.md) pairs each input cloud with its
independent reference mesh. The validator checks the sizes and SHA-256 hashes
of all 54 files (374,165,288 bytes) against the
[asset manifest](example/lowdim/evaluation_assets.json).

Geometry sources include
the [ABC Dataset](https://deep-geometry.github.io/abc-dataset/),
the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)
and the [Open3D MonkeyModel](https://www.open3d.org/docs/release/python_api/open3d.data.MonkeyModel.html).
To regenerate the analytic reference meshes, use
[generate_analytic_reference_meshes.py](03_evaluation/generate_analytic_reference_meshes.py).

## Installation

Use Python 3.10–3.12 on a 64-bit Linux server. Full experiments require an
NVIDIA GPU and a PyTorch build compatible with the server's CUDA driver.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the appropriate CUDA-enabled PyTorch build first.
python -m pip install -r requirements.txt
python tools/validate_release.py --profile source
```

Alternatively, use Conda.

```bash
conda env create -f environment.yml
conda activate score-guided-reconstruction
```

## Quick start

For a quick CPU check, run `python tools/smoke_test_lowdim.py`. It trains
on 256 synthetic points in a temporary directory and prints `"status": "ok"`
on success.

The CUDA examples use the same input file for training and reconstruction.
Replace `/path/to/points.npy` in both commands and use a separate output
directory for each dataset.

### Three-dimensional point cloud

Use a CSV or NumPy (`.npy`) file with one finite `x, y, z` triple per row.
For example, the repository includes
`datasets/Bunny/bunny_surface_points_250k_20260526.csv`.

```bash
python 01_lowdim_sgr/code/main.py \
  --point-cloud /path/to/points.npy \
  --output-dir runs/my_3d_dataset \
  --device cuda

python 01_lowdim_sgr/code/reconstruct.py \
  --checkpoint runs/my_3d_dataset/implicit_function/best.pt \
  --point-cloud /path/to/points.npy \
  --out-mesh-npz runs/my_3d_dataset/reconstruction/zero_mesh.npz \
  --out-stats runs/my_3d_dataset/reconstruction/stats.json \
  --device cuda
```

`zero_mesh.npz` contains the mesh vertices and triangle indices (`vertices`
and `faces`). The extractor keeps every connected component on a `360^3`
grid with 10% padding on each side of the input bounding box. For large
score caches, `01_lowdim_sgr/code/plan_gaussian_knn.py` estimates how
many neighbors to use.

### High-dimensional point cloud

Use a finite numeric `N x D` NumPy array (`.npy`) with at least 10 points
(`N >= 10`) and more than three coordinates per point (`D > 3`).

```bash
python 02_highdim_sgr/code/main.py \
  --point-cloud /path/to/points.npy \
  --output-dir runs/my_highdim_dataset \
  --device cuda

python 02_highdim_sgr/code/reconstruct.py \
  --point-cloud /path/to/points.npy \
  --checkpoint runs/my_highdim_dataset/implicit_function/best.pt \
  --output-dir runs/my_highdim_dataset/reconstruction \
  --device cuda
```

The reconstruction directory contains `zero_points_physical.npy` in the
input coordinate system and `zero_points_normalized.npy` in the coordinate
system used for training.

## Paper experiments

The six high-dimensional examples generate point clouds from known surface
equations. `--dry-run` previews data generation, training, reconstruction
and evaluation.

```bash
python tools/reproduce_highdim.py --examples all --dry-run
python tools/reproduce_highdim.py \
  --examples all \
  --output-root runs/paper_highdim \
  --device cuda
```

To re-evaluate the 27 saved 3D meshes, fetch and verify the files first.
The last command updates `result/evaluation.json` and `result/summary.json`
in each example directory.

```bash
git lfs pull
python tools/validate_release.py --profile results
python tools/validate_release.py \
  --profile lowdim-evaluation \
  --asset-root .
python 03_evaluation/evaluate_lowdim_benchmark.py \
  --asset-root .
```

The supplementary [small-noise experiment](experiments/empirical_vs_trained_small_sigma/)
compares scores estimated from the k nearest neighbors (KNN) with scores
learned by denoising score matching (DSM).

## Repository map

| Path | Purpose |
|---|---|
| `01_lowdim_sgr/code/` | 3D score construction, implicit-field learning and mesh extraction |
| `02_highdim_sgr/code/` | High-dimensional score learning and zero-set reconstruction |
| `03_evaluation/` | Independent evaluation and table generation |
| `experiments/empirical_vs_trained_small_sigma/` | KNN and DSM score comparison |
| `example/` | Paper configurations, retained outputs and analytic definitions |
| `tools/` | Validation, reproduction and result-packaging utilities |
| `docs/` | Reproducibility, data, environment and release validation |

## Documentation

- [Reproducing the paper experiments](docs/REPRODUCIBILITY.md)
- [Manuscript formulas, table checks and their limits](docs/PAPER_ALIGNMENT.md)
- [Evaluation data, sources and result packages](docs/DATA_LAYOUT.md)
- [Linux server and CI environments](docs/TESTED_ENVIRONMENTS.md)
- [Validation commands and coverage](docs/VALIDATION.md)
- Implementation notes for [3D SGR](01_lowdim_sgr/README.md) and
  [high-dimensional SGR](02_highdim_sgr/README.md)

The configurations record seeds and protocol parameters. Results can vary
with the GPU and the versions of CUDA, PyTorch and scientific libraries.

## Citation

[Software citation](CITATION.cff)

```bibtex
@software{zhang2026scoreguided,
  author  = {Shiliang Zhang},
  title   = {Score-Guided Reconstruction},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/zhangshiliang502-droid/score-guided-reconstruction}
}
```

## License

Repository-authored source code, documentation, configurations and analytic
definitions are released under the [MIT License](LICENSE). Retained
checkpoints, reconstructed meshes and evaluation artifacts are research
artifacts and are not granted a separate MIT license. Their provenance and
applicable upstream terms are described in [`ARTIFACTS.md`](ARTIFACTS.md).
