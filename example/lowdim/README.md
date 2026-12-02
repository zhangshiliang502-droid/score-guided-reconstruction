# Three-dimensional paper results

The 27 selected SGR results cover 20 ABC geometries and seven named or
synthetic surfaces.

| Record | Contents |
|---|---|
| `config/training.json` | Data identity, normalization, score support, loss, seed and extraction protocol |
| `dataset/reference.json` | Independent reference mesh, transform and evaluation offset |
| `result/implicit_function/best.pt` | Selected SIREN checkpoint |
| `result/reconstruction/zero_mesh.npz` | Complete `360^3`, 10%-padded zero mesh |
| `result/reconstruction/stats.json` | Extraction domain and mesh statistics |
| `result/evaluation.json` | Full metric record |
| `result/summary.json` | Compact paper result |

All runs had a budget of 100,000 updates. The selected checkpoint may come
from an earlier step in the run.

Git LFS holds the checkpoints, meshes and 54 evaluation inputs.
`evaluation_assets.json` lists the relative path, size and SHA-256 for each
file under [datasets/](../../datasets/README.md). After `git lfs pull`,
run the validator from the repository root.

```bash
python tools/validate_release.py --profile lowdim-evaluation --asset-root .
```

The listed inputs suffice for exact re-evaluation. Retraining the selected
models requires additional dense score support.

Aggregate SGR--DWG results are in `summary/unified_bbox10/`, with selected DWG
settings in `summary/dwg_configurations/`.
