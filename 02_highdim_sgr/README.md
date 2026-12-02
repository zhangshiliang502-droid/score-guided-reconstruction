# High-dimensional Energy-SGR

This module reconstructs a codimension-one hypersurface from an `N x D` NPY
array with `D > 3`.

```text
point cloud + metadata
└── main.py
    ├── construct_score.py  conservative Energy checkpoint
    └── train_phi.py        implicit SIREN checkpoint

best.pt + reconstruct.py  ->  normalized and physical zero-set points
```

`construct_score.py` trains an EnergyMLP at `sigma=0.01`. Its output is the
scaled energy `U = sigma*E`, giving the conservative score
`-grad(U)/sigma = -grad(E)` in the paper's notation. `train_phi.py` fits
the implicit field `Phi` with a SIREN (four hidden layers of 128 units,
`omega0=20`) using the local score-pull and global direction losses. The
corresponding nonnegative potential is `H = Phi^2 / 2`.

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
