# Manuscript and repository correspondence

The 2026-11-13 audit compared this repository with the 2026-11-12 LaTeX
snapshot of *Potential Learning from Diffusion-Model Scores for Implicit
Manifold Reconstruction* by Shiliang Zhang, Yiming Xu and Jiayu Zhai.
The checked manuscript source has SHA-256
`6d8beefed50d721a7124eaf99f7a858ba9d7c92639ad69a2b6e24d0f8998fcc2`.

## Method and protocol

| Manuscript item | Implementation and interpretation |
|---|---|
| Implicit representation | The network outputs `Phi`. The associated nonnegative potential is `H = Phi^2 / 2`; both have the same zero set. |
| Mean/max-radius normalization | Both pipelines center the input by its empirical mean and divide by its maximum centered radius. Re-evaluation uses the saved training mean and scale. |
| Local sampling | Choose an input point and a unit direction uniformly. The offset in that direction has radius `r = max(2.5*sigma + sigma*xi, 0)`, with `xi ~ N(0,1)`. |
| Global sampling | Uniform sampling in the normalized input bounding box with 30% of each coordinate span added on each side. |
| Empirical score | `01_lowdim_sgr/code/construct_score.py` subtracts the query from the Gaussian-weighted neighbor mean and divides by `sigma^2`. By default it uses the input cloud as support. The selected paper models used additional dense support. |
| Conservative score | `02_highdim_sgr/code/construct_score.py` learns `U = sigma*E`. The score `-grad(U)/sigma` equals the manuscript's `-grad(E)`. |
| Score-pull loss | `1000 * mean(\|\|Phi*grad(Phi)/\|\|grad(Phi)\|\| + sigma^2*score\|\|^2)`. A lower bound on the gradient norm in the denominator keeps the division stable near zero. |
| Exterior direction loss | `lambda_dir * mean(1-cos(-grad(Phi^2), score))`. The 3D per-dataset weight is recorded as `lambda_global`; all six high-dimensional configurations use 20. |
| SIREN | Four hidden layers, width 128, `omega0=20`, one scalar output. The 3D analytic chain-rule gradient is mathematically equivalent to automatic differentiation, including parameter derivatives. |
| 3D extraction | Marching cubes on a `360^3` grid, 10% input-box padding per side, all components retained. |
| High-dimensional extraction | One million uniform box candidates, 20 bounded Newton steps, maximum step 0.1, squared-gradient denominator bounded below by `1e-12`, box clipping, acceptance at `abs(Phi)<=1e-4` and gradient norm `>1e-6`, 250,000 retained points. |
| 3D distance metrics | One million independent area-weighted samples per mesh. Nearest sample distances approximate point-to-surface RMSE and define the squared bidirectional Chamfer estimate. |
| 3D ghosts | A component counts as a ghost when its median vertex distance to the full input cloud exceeds three times that cloud's median eighth-neighbor spacing. The reported ratio is area-weighted. |
| High-dimensional evaluation | All 100,000 input projections must converge. Estimate median eighth-neighbor spacing from 250,000 reference points. A reconstructed point is a ghost if its reference distance exceeds three times that median. |

New caches and the configuration records call the local sampling rule
`clamped_gaussian`. Saved checkpoints call it `gaussian_abs`. The original
dense-cache generator set negative radii to zero. Version-4 readers accept
the old name only with the `clamp_zero` policy and the other required
sampling metadata.

## Recorded numerical results

All 342 numeric cells in manuscript Tables 1–4 match the repository records
at the precision printed in the paper.

| Table | Checked records | Numeric cells |
|---|---|---:|
| 1: RMSE | 27 rows, both methods and DWG/SGR ratios | 81 |
| 2: squared Chamfer | 27 rows, both methods and DWG/SGR ratios | 81 |
| 3: ghost components | 27 rows, both methods' component counts, ghost counts and area percentages | 162 |
| 4: high-dimensional results | Six rows, RMSE, squared Chamfer and ghost ratio | 18 |

For all 27 cases, the SGR evaluation records and run summaries agree with
the aggregate table at the precision shown. Each checkpoint matches the
recorded architecture, normalization, training seed, selected step, loss
weight, score bandwidth and KNN size.

SGR has lower RMSE in 24 cases and lower Chamfer distance in 23. The median DWG/SGR
ratios round to 1.270 for RMSE and 1.609 for Chamfer. All SGR ghost counts
are zero. The DWG ghost areas round to 4.679% for CV2Radial and 18.386% for
Sphere.

The aggregate records are under
[`example/lowdim/summary/unified_bbox10/`](../example/lowdim/summary/unified_bbox10/).
The six high-dimensional configurations and summaries are under
[`example/highdim/`](../example/highdim/README.md).

## File names and supplementary experiments

In the numbered source directories, `lowdim` refers to the 3D ambient-space
benchmark. The scripts use the recorded dataset identifiers, source mesh
names and schema versions.

- `01_lowdim_sgr/code/reconstruct_lowdim_benchmark.py` extracts meshes from
  all 27 selected SGR models on their recorded domains.
- `03_evaluation/evaluate_lowdim_benchmark.py` re-evaluates all 27 saved SGR
  meshes and updates their individual records.
- `03_evaluation/evaluate_lowdim_comparison.py` compares independently
  extracted SGR and DWG results and writes the aggregate tables.

The supplementary small-noise score comparison falls outside manuscript
Tables 1–4. Its sphere table is `table_sphere_score_comparison.tex`. See the
[experiment notes](../experiments/empirical_vs_trained_small_sigma/README.md).

## Verification scope

The audit checked the manuscript values, source formulas, configurations,
3D checkpoint metadata and SHA-256 hashes of all 54 evaluation inputs.
The formula tests cover the Gaussian log-density gradient, analytic SIREN
derivatives, loss sign, gradient normalization, radius clamping, energy
scaling and Newton acceptance rules. A short CPU training run checks the
end-to-end pipeline. The audit excluded full GPU retraining and a fresh
calculation of the complete set of benchmark metrics.

Re-evaluating the original Table 4 runs requires their trained models and
reconstructed point sets. The release contains the six summaries and runnable
configurations. The selected 3D models used version-2 dense-support caches,
which are unavailable here. The trainer accepts version-4 input-cloud caches.
The release also excludes DWG meshes and run logs, the full parameter search
records and manuscript figures.

For commands and test coverage, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
and [VALIDATION.md](VALIDATION.md).
