# Paper experiments

The numbered directories at the repository root contain the training and
evaluation code.

## Three-dimensional results

The 27 selected examples follow one layout:

```text
example_<dataset>/
├── config/training.json
├── dataset/reference.json
└── result/
    ├── summary.json
    ├── evaluation.json
    ├── implicit_function/best.pt
    └── reconstruction/{zero_mesh.npz,stats.json}
```

Each configuration records the normalization, score support, optimization and
mesh extraction settings. Its reference record identifies the independent
geometry used for evaluation. Git LFS holds the checkpoints, reconstructed
meshes and 54 evaluation files (27 input clouds and 27 reference meshes).
Use the repository root as `--asset-root`. The inputs are listed in the
[dataset index](../datasets/README.md).

See the [comparison with Diffusing Winding Gradients (DWG)](lowdim/summary/unified_bbox10/table.md)
and the [3D run directory guide](lowdim/README.md).

## High-dimensional results

The six analytic examples contain:

```text
example_<D>d/
├── analytic_expression.py
├── config/training.json
└── result/summary.json
```

```bash
python tools/reproduce_highdim.py --examples example_6d --dry-run
python tools/reproduce_highdim.py --examples example_6d --device cuda
```

The six geometries and their dimensions are listed in
[highdim/README.md](highdim/README.md).
