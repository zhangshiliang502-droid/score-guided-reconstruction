# Score-Guided Reconstruction

Official implementation of *Potential Learning from Diffusion-Model Scores
for Implicit Manifold Reconstruction*.

SGR fits a scalar implicit field `Phi` to an unorganized point cloud. The zero
set `Phi = 0` represents the target codimension-one manifold and is also the
zero set of the nonnegative potential `H = Phi^2 / 2`. In three dimensions SGR
extracts a triangle mesh. In higher dimensions it returns points on the zero set.

## Get the code and data

Install Git and Git LFS, then clone the repository and fetch the data.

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
| Paper tables | SGR results and comparisons with DWG |
| 3D evaluation inputs | 27 input clouds and 27 reference meshes in `datasets/`, via Git LFS |

Each of the 27 selected 3D checkpoints comes from a run with a budget of
100,000 updates. The run summary gives the selected step, which can be earlier
than the final update. Exact retraining requires the original dense score
support, which is unavailable in this release.

## Data access

Each 3D case has one input point cloud and one independent reference mesh.
The validator checks all 54 files against their recorded sizes and SHA-256
hashes. See the [dataset index](datasets/README.md).

```bash
git lfs install
git lfs pull
python tools/validate_release.py --profile lowdim-evaluation --asset-root .
```

The evaluation inputs alone total 374,165,288 bytes. Geometry sources include
the [ABC Dataset](https://deep-geometry.github.io/abc-dataset/),
the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)
and the [Open3D MonkeyModel](https://www.open3d.org/docs/release/python_api/open3d.data.MonkeyModel.html).
The [asset manifest](example/lowdim/evaluation_assets.json) lists paths and
hashes. To regenerate the analytic reference meshes, use
[generate_analytic_reference_meshes.py](03_evaluation/generate_analytic_reference_meshes.py).
For attribution and terms covering data, checkpoints and meshes, see
[ARTIFACTS.md](ARTIFACTS.md).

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

For a Conda environment, use the supplied environment file.

```bash
conda env create -f environment.yml
conda activate score-guided-reconstruction
```

See [`docs/TESTED_ENVIRONMENTS.md`](docs/TESTED_ENVIRONMENTS.md) for the
supported software range, CI matrix and server checks.

## Quick start

### Three-dimensional point cloud

Input is a finite numeric `N x 3` CSV or NPY array.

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

The extractor keeps every connected component of the zero set on a `360^3`
grid. The grid covers the input bounding box plus 10% padding on each side.
For large score caches, use `01_lowdim_sgr/code/plan_gaussian_knn.py` to
choose the number of neighbors.

### High-dimensional point cloud

Input is a finite numeric `N x D` NPY array with `D > 3`.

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

For evaluation and paper reproduction commands, see
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Paper experiments

The six high-dimensional examples generate their own analytic data.

```bash
python tools/reproduce_highdim.py --examples all --dry-run
python tools/reproduce_highdim.py \
  --examples all \
  --output-root runs/paper_highdim \
  --device cuda
```

To inspect or re-evaluate the saved 3D results, run the validator and evaluator.

```bash
git lfs pull
python tools/validate_release.py --profile results
python tools/validate_release.py \
  --profile lowdim-evaluation \
  --asset-root .
python 03_evaluation/evaluate_lowdim_benchmark.py \
  --asset-root .
```

A supplementary experiment compares empirical KNN scores with trained DSM
scores at small noise scales. The paper's Tables 1–4 cover the main benchmark.
See the [small-noise experiment](experiments/empirical_vs_trained_small_sigma/).

## Repository map

| Path | Purpose |
|---|---|
| `01_lowdim_sgr/code/` | 3D score construction, implicit-field learning and mesh extraction |
| `02_highdim_sgr/code/` | High-dimensional score learning and zero-set reconstruction |
| `03_evaluation/` | Independent evaluation and table generation |
| `experiments/empirical_vs_trained_small_sigma/` | Empirical-versus-trained score ablation |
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

GitHub reads the software citation from [CITATION.cff](CITATION.cff).
The corresponding BibTeX entry is below.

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
