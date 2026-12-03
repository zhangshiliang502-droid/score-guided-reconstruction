# High-dimensional Energy-SGR

The input is a NumPy array with `N >= 10` points and `D > 3` coordinates
per point. The output is a point cloud on a `(D - 1)`-dimensional surface.

```text
point cloud
└── main.py
    ├── input_metadata.json
    ├── construct_score.py  energy model checkpoint
    └── train_phi.py        implicit_function/best.pt

best.pt + point cloud + reconstruct.py  ->  normalized and physical zero-set points
```

`construct_score.py` trains an energy network at noise scale `sigma=0.01`.
Its output is the scaled energy `U = sigma*E`. The score is the negative
energy gradient `-grad(U)/sigma = -grad(E)`.

`train_phi.py` fits the field `Phi` with a sinusoidal network (SIREN) using
four hidden layers of 128 units and `omega0=20`. The loss combines local
score-pull and global direction terms. The potential `H = Phi^2 / 2` and
`Phi` have the same zero set.

`reconstruct.py` samples the normalized bounding box and uses the bounded
Newton update in `projection.py` to project candidates to `Phi=0`. Points that
fail the residual or gradient criteria are rejected.

For the paper examples, `generate_paper_data.py` and the evaluator use the
analytic expressions. Training and reconstruction take the sampled point
clouds as input.

Preview the commands for the 6D example with `--dry-run`.

```bash
python tools/reproduce_highdim.py --examples example_6d --dry-run
```

See [`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) for the complete
workflow and [`example/highdim/README.md`](../example/highdim/README.md) for the
six analytic geometries.
