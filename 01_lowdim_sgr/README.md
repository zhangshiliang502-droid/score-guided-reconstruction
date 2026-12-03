# Three-dimensional SGR

The 3D pipeline fits a surface to an unordered `N x 3` point cloud. At each
query point it estimates the score from the Gaussian-weighted mean of the
k nearest neighbors (KNN). A network with sinusoidal activations (SIREN)
learns a scalar field `Phi`. The surface is the zero set of both `Phi` and
the nonnegative potential `H = Phi^2 / 2`.

## Pipeline

```text
point cloud
├── plan_gaussian_knn.py  optional KNN support planning
└── main.py
    ├── construct_score.py  Gaussian-KNN score cache
    └── train_phi.py        implicit_function/best.pt

best.pt + point cloud + reconstruct.py  ->  zero_mesh.npz
```

The code subtracts the input mean and divides by the maximum centered radius.
The Gaussian bandwidth `sigma` uses these normalized coordinates. For each
local query the sampler draws an input point and a unit direction uniformly,
then uses radius `max(2.5*sigma + sigma*xi, 0)` for `xi ~ N(0,1)`. Both
`clamped_gaussian` and the older checkpoint label `gaussian_abs` refer to
this rule. If the proposed radius is negative, the query stays at its anchor.
Global queries come from the normalized bounding box with 30% padding.
`models.py` computes the SIREN input gradient analytically.

The planner estimates how many neighbors cover 98% and 99% of the Gaussian
kernel mass. Set `--num-samples` to the size of the point set used to
estimate the score. This example assumes 40 million samples.

```bash
python 01_lowdim_sgr/code/plan_gaussian_knn.py \
  --point-cloud /path/to/points.npy \
  --num-samples 40000000 \
  --sigma 0.002 \
  --json-out runs/gaussian_knn_plan.json
```

`reconstruct.py` evaluates the field on a `360^3` grid over the physical input
bounding box with 10% padding on each side. Marching cubes extracts every
connected component at level zero.

By default, `main.py` builds the score cache from the input cloud. To reuse
one, pass a validated version-4 input-cloud cache with `--score-cache-pt`.
The 27 published models used version-2 caches built from additional dense
surface samples. The bundled data suffice to re-evaluate the saved meshes.
Exact retraining requires the original samples or caches and a compatible
trainer. The release includes neither the dense samples nor those caches.

`reconstruct_lowdim_benchmark.py` runs extraction for all 27 selected checkpoints
using their recorded `360^3`, 10%-padded domains.

For commands and data requirements, see the [quick start](../README.md) and
[reproduction guide](../docs/REPRODUCIBILITY.md).
