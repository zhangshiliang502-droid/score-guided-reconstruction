# Release validation

For experiment commands and data sources, see
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [DATA_LAYOUT.md](DATA_LAYOUT.md).

## Included release material

| Material | Location |
|---|---|
| Source code, configurations and analytic definitions | Ordinary Git files |
| 27 selected 3D checkpoints and 27 reconstructed meshes | Git LFS |
| 27 exact input point clouds and 27 independent reference meshes | `datasets/`, through Git LFS |
| Six high-dimensional analytic experiment definitions | `example/highdim/` |
| Evaluation records and publication tables | `example/lowdim/` and `example/highdim/` |
| Software license | `LICENSE` |
| Artifact provenance and use notice | `ARTIFACTS.md` |
| Citation metadata | `CITATION.cff` |

The 54 inputs are subject to their original source terms. The input bundle
excludes dense score caches, run directories, logs and machine-specific files.
See [ARTIFACTS.md](../ARTIFACTS.md).

## Validation profiles

```bash
python tools/validate_release.py --profile source
python tools/validate_release.py --profile results
python tools/validate_release.py \
  --profile lowdim-evaluation \
  --asset-root .
python tools/reproduce_highdim.py --examples all --dry-run
python -m unittest discover -s tests -v
python tools/smoke_test_lowdim.py
```

The checks cover Python syntax in the method and experiment code, the 27
low-dimensional and six high-dimensional experiment records, Git LFS rules,
checkpoint metadata, mesh structure, relative paths and the 54-file manifest.
The `lowdim-evaluation` profile also checks each input's size and SHA-256.

`tests/test_paper_formulas.py` checks score and energy conventions, the exact
SIREN chain-rule derivatives, the local/global loss, clamped local sampling,
legacy sampling labels and bounded Newton projection. For the checks against
the manuscript, see [PAPER_ALIGNMENT.md](PAPER_ALIGNMENT.md).

## Data paths

The 3D evaluator reads `datasets/` under `--asset-root`. For the bundled
inputs, run from the repository root with `--asset-root .`. Experiment records
store relative paths. For new runs, choose the output directory when launching
the script.

## Reproducibility boundary

The supplied code fits new point clouds and regenerates the analytic
high-dimensional datasets. All saved 3D results can be inspected and checked
against the bundled evaluation inputs. Retraining the selected 3D checkpoints
requires the original dense score caches, which are unavailable here.
