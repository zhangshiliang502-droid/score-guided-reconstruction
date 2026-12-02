# Data availability

Git LFS holds the 3D evaluation inputs for *Potential Learning from
Diffusion-Model Scores for Implicit Manifold Reconstruction*. The source
and use terms for each dataset are listed below.

## Availability summary

| Resource | Included | Access | Verification |
|---|---|---|---|
| Source code and 33 experiment configurations | Yes | Ordinary Git clone | `validate_release.py --profile source` |
| Selected 3D checkpoints and meshes | Yes | Git LFS | `validate_release.py --profile results` |
| 27 3D input clouds and 27 independent reference meshes | Yes | `datasets/`, through Git LFS | `--profile lowdim-evaluation --asset-root .` |
| Dense score support for selected 3D models | No | Original training caches or score-support samples | Required for exact retraining of the selected checkpoints |
| Six analytic high-dimensional datasets | Generated on demand | Included analytic definitions and configurations | `--profile highdim-data` |

## Download and validate the 3D inputs

Run these commands from the repository root to fetch the saved outputs and
check the evaluation inputs.

```bash
git lfs install
git lfs pull
python tools/validate_release.py --profile lowdim-evaluation --asset-root .
```

The 54 evaluation files total 374,165,288 bytes (about 374 MB), excluding
checkpoints and reconstructions. Cloning without the LFS download leaves
pointer files in the checkout. The validator rejects those pointers.

Each of the 27 examples uses one complete input cloud and one independent
reference mesh. The asset manifest at `example/lowdim/evaluation_assets.json`
lists their original relative paths, byte counts and SHA-256 hashes. For
links by dataset, see the [dataset index](../datasets/README.md).

For the bundled data, the asset root is the repository root.

```text
<repository-root>/
└── datasets/
    ├── Bunny/
    ├── Knot/
    ├── Armadillo/
    ├── Monkey/
    ├── Sphere/
    ├── FlowerPetal/
    ├── CV2Radial_a020_f16/
    ├── ABC_Official_Selected_8/
    ├── ABC_Official_Additional_12/
    └── source_meshes/
```

To re-evaluate all saved SGR meshes, run the batch evaluator.

```bash
python 03_evaluation/evaluate_lowdim_benchmark.py --asset-root .
```

To use an external copy, pass `--asset-root /path/to/assets`. It must contain
the same `datasets/` layout and match all 54 hashes. Selecting different
upstream components or resampling the points changes the evaluation inputs.

## Source provenance and applicable terms

| Group | Source | Included paper inputs | Applicable terms |
|---|---|---|---|
| ABC | [ABC Dataset v00](https://deep-geometry.github.io/abc-dataset/) | 20 selected reference components and 20 author-generated point clouds | Follow the ABC license notice and [Onshape Terms of Use](https://www.onshape.com/en/legal/terms-of-use), and cite the ABC dataset |
| Bunny and Armadillo | [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/) | Two reference meshes and two author-generated point clouds | Follow the usage conditions on the official source page and acknowledge the source |
| Monkey | [Open3D MonkeyModel](https://www.open3d.org/docs/release/python_api/open3d.data.MonkeyModel.html) | One reference mesh and one author-generated point cloud | Follow the terms supplied with the upstream asset |
| Sphere, CV2Radial and FlowerPetal | [`generate_analytic_reference_meshes.py`](../03_evaluation/generate_analytic_reference_meshes.py) | Three analytic reference meshes and three exact training clouds | Repository-authored analytic code is covered by the repository license |
| Knot | Author-supplied geometry | One reference mesh and one exact input cloud | This repository does not assert additional third-party rights |

Third-party geometry used in these experiments retains its original terms.
The MIT license covers the repository's own code. See [ARTIFACTS.md](../ARTIFACTS.md).

After fetching the inputs, this command rebuilds the manifest from the files
on disk and records the source group for each one.

```bash
python tools/build_lowdim_asset_manifest.py --asset-root .
```

The included definitions generate reference meshes for Sphere, CV2Radial and
FlowerPetal. For exact re-evaluation, use the hash-verified Git LFS copies.

## Dense 3D score support

For a new point cloud, the 3D trainer builds a Gaussian-KNN score cache or
reads a compatible cache with `main.py --score-cache-pt`. The 54 files in the
evaluation manifest suffice to re-evaluate the saved results. Exact
retraining of a selected paper model requires its original dense external
cache or score-support samples. Neither is distributed here.

## Analytic high-dimensional data

The generator builds all six high-dimensional datasets from the supplied
analytic definitions.

```bash
python tools/reproduce_highdim.py --examples all --stages generate
python tools/validate_release.py --profile highdim-data
```

The generated arrays and metadata are excluded from Git. Rerun the generator
with the recorded configurations and seeds to recreate them.
