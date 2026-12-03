# Evaluation

The evaluation scripts run separately from training and read checkpoints
without modifying them.

## Three-dimensional metrics

By default, `evaluate_lowdim_reconstruction.py` independently samples one
million points on each mesh and uses the saved training normalization for
all distances.

- **Root mean square error (RMSE)** estimates point-to-surface error from
  each reference sample to its nearest reconstruction sample.
- **Squared Chamfer distance** sums the mean squared nearest-neighbor
  distances in both directions.
- **Ghost components** are connected components whose median vertex distance
  to the input cloud exceeds three times the median distance from each input
  point to its eighth nearest neighbor. The evaluator reports their count
  and their share of the total mesh area.

## High-dimensional metrics

`evaluate_highdim_reconstruction.py` projects 100,000 input points and evaluates
250,000 retained reconstruction points for the paper benchmark. A point
is a ghost when its reference distance is strictly greater than three times
the median eighth-nearest-neighbor spacing of the configured reference sample.

The evaluator rejects nonconverged projections and checkpoints whose recorded
architecture, loss or projection settings disagree with the configuration.

## Entry points

| Script | Purpose |
|---|---|
| `evaluate_lowdim_reconstruction.py` | Evaluate one 3D mesh |
| `evaluate_lowdim_benchmark.py` | Re-evaluate all 27 retained SGR meshes |
| `evaluate_lowdim_comparison.py` | Compare Score-Guided Reconstruction (SGR) with Diffusing Winding Gradients (DWG) |
| `generate_analytic_reference_meshes.py` | Generate independent analytic 3D references |
| `evaluate_highdim_reconstruction.py` | Evaluate a high-dimensional zero set |

For benchmark commands, see [docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md).
