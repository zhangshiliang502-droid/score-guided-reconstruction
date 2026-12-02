# Three-dimensional SGR

This module reconstructs a codimension-one surface from an unorganized
`N x 3` point cloud. It estimates a Gaussian-smoothed score, learns a scalar
SIREN implicit field `Phi`, and extracts the zero level set. The paper's
nonnegative potential is `H = Phi^2 / 2`.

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
For each local query it draws an input point and a unit direction uniformly,
then uses radius `max(2.5*sigma + sigma*xi, 0)` for `xi ~ N(0,1)`. Both
`clamped_gaussian` and the older checkpoint label `gaussian_abs` refer to
this rule. If the proposed radius is negative, the query stays at its anchor.
Global queries come from the normalized bounding box with 30% padding.
`models.py` computes the SIREN input gradient analytically.

Before building a large score cache, estimate the K values for 98% and 99%
of the Gaussian kernel mass.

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
The paper runs used version-2 dense-support caches. The bundled data suffice
to re-evaluate the saved results. Exact retraining also needs the original
dense support and a trainer that reads its cache format. The version-2
caches are unavailable in this release.

`reconstruct_lowdim_benchmark.py` runs extraction for all 27 selected checkpoints
using their recorded `360^3`, 10%-padded domains.

For commands and data requirements, see the [quick start](../README.md) and
[reproduction guide](../docs/REPRODUCIBILITY.md).
