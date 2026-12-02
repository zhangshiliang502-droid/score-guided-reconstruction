# Empirical score versus trained score at small noise scales

This experiment compares the 3D method's empirical Gaussian-weighted KNN
score with direct DSM and conservative energy-based DSM on Bunny, Gargoyle
and Flower. The unit sphere supplies an analytic reference score.

These experiments supplement the paper's 27-shape reconstruction benchmark
and fall outside Tables 1–4. The sphere report writes
`results/sphere/table_sphere_score_comparison.tex`.

## Real-shape validation

For every shape, the sampler subtracts the float32 point-cloud mean and
divides by the maximum centered radius, as in the reconstruction code. It
samples Bunny and Flower uniformly by area on their reference meshes. The
Gargoyle reference is an oriented scan with no closed triangle mesh, so the
sampler draws points continuously from local tangent patches fitted to the
scan.

For each shape the empirical estimator uses a fixed set of 40M clean support
points. It chooses the number of neighbors automatically to retain 99% of the
local Gaussian mass with a safety margin. Both DSM baselines sample the same
clean distribution and train a four-block, 256-wide residual MLP for 30,000
updates with batches of 4,096 (122.88M noisy examples per model). Training
uses a separate model for each noise scale (`sigma = 0.01`, `0.005`, `0.002`)
and seed (`20260828`, `20260829`, `20260830`), for 54 models across the three
shapes. DSM results report the mean ± sample standard deviation across seeds.

## Real-shape small-noise result

The table gives results at `sigma = 0.002`. Surface residual is the mean
distance to the independent 2M-point reference after one score-based denoising
step, divided by `sigma`. The normal-slope ratio measures the restoring slope
over offsets in `[-sigma, sigma]` along the normal. Its ideal value is one.

| Shape | Score estimator | Surface residual / `sigma` ↓ | Normal-slope ratio → 1 |
|:---|:---|---:|---:|
| Bunny | Empirical KNN | **0.3517** | **0.995** |
|  | Direct DSM | 0.7163 ± 0.0196 | 0.358 ± 0.043 |
|  | Energy DSM | 0.8065 ± 0.0206 | 0.194 ± 0.038 |
| Gargoyle | Empirical KNN | **0.4221** | **0.893** |
|  | Direct DSM | 0.8996 ± 0.0070 | 0.131 ± 0.012 |
|  | Energy DSM | 0.9153 ± 0.0073 | 0.107 ± 0.019 |
| Flower | Empirical KNN | **0.5071** | **0.999** |
|  | Direct DSM | 1.0197 ± 0.0003 | 0.0019 ± 0.0003 |
|  | Energy DSM | 1.0192 ± 0.0008 | 0.0021 ± 0.0013 |

Across these three shapes at `sigma = 0.002`, empirical KNN has about
50%–56% lower one-step residuals than the trained estimators. Its restoring
slope stays close to one. The trained fields have smoother normal transitions.
On Flower their slope ratios are 0.0019 (direct DSM) and 0.0021 (energy DSM).
Empirical KNN also has lower residuals at `sigma = 0.005` and `0.01`. The
gap grows as the noise scale decreases.

![One-step surface residual](results/real_shapes/figure_real_shapes_surface.png)

![Normal-slope ratio](results/real_shapes/figure_real_shapes_slope.png)

### Result files

- A [LaTeX table for all shapes, methods and noise scales](results/real_shapes/table_real_shapes.tex).
- [Aggregate measurements](results/real_shapes/summary.csv) and
  [measurements by seed](results/real_shapes/per_run.csv).
- [Measured normal score profiles](results/real_shapes/normal_profiles.csv).
- The [sampling rules, file hashes, seeds, model settings and KNN sizes](results/real_shapes/protocol.json).
- A [training summary](results/real_shapes/training_trace_summary.csv) and
  [optimization logs for all 54 models](results/real_shapes/training_logs/).

## Reproduce the real-shape comparison

Install the method and reporting dependencies from the repository root:

```bash
python -m pip install -r experiments/empirical_vs_trained_small_sigma/requirements.txt
```

Fetch the bundled inputs with `git lfs pull`.
The launcher uses the repository root as `ASSET_ROOT` and
accepts any subset of `bunny`, `gargoyle` and `flower` through `DATASETS`.

The bundled inputs suffice for Bunny. Gargoyle also needs a normalization
cloud and an oriented scan. Repeating the reported Flower run requires its
original reference mesh. See the [input requirements](assets/README.md) for
acquisition details and hashes, and the [protocol](results/real_shapes/protocol.json)
for the files used in the reported runs.

To run Bunny on one GPU, start at the repository root.

```bash
cd experiments/empirical_vs_trained_small_sigma
DATASETS=bunny GPU_IDS=0 bash launch_real_shapes.sh
```

To run all three shapes from that experiment directory:

```bash
GPU_IDS="0 1 2" \
GARGOYLE_POINT_CLOUD=/path/to/gargoyle_pointcloud_100k.csv \
FLOWER_SURFACE=/path/to/flower_reference_mesh.npz \
STEPS=30000 \
N_SUPPORT=40000000 \
N_REFERENCE=2000000 \
OUTPUT_ROOT=outputs/real_shapes_30k \
bash launch_real_shapes.sh
```

The launcher prepares fixed supports and independent references, trains the
direct and energy DSM models, and writes the tables and figures. Git excludes
the checkpoints and dense supports. Rerun the preparation step to rebuild
the supports. Relative `OUTPUT_ROOT` paths start in the experiment directory.

## Analytic sphere control

On the unit sphere the Gaussian-smoothed population score has an analytic
expression, so all estimators can be compared directly with the exact score.
See the [experiment code](experiment.py), [launcher](launch_server.sh) and
[sphere results](results/sphere/).

From the experiment directory, run it on one GPU with:

```bash
STEPS=30000 OUTPUT_ROOT=outputs/sphere_30k bash launch_server.sh
```

Set `GPU_IDS="0 1 2 3"` to distribute training jobs across four GPUs.

## Reported quantities

- `denoise_rmse_over_sigma` is the RMSE to the paired clean sample after one
  score step, divided by `sigma`.
- `surface_mae_over_sigma` is the mean distance to the independent surface
  reference after one score step, divided by `sigma`.
- `angle_mean_deg` is the mean direction error relative to the paired clean
  displacement where that displacement is at least `0.25 * sigma`.
- `normal_slope_ratio` is the fitted restoring slope over normalized normal
  offsets. One is ideal. Values below one indicate an over-smoothed transition.
