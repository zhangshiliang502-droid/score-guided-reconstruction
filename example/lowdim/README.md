# Three-dimensional paper results

The 27 selected SGR results cover 20 ABC geometries and seven other surfaces
(Armadillo, Bunny, `CV2Radial_a020_f16`, FlowerPetal, Knot, Monkey and Sphere).

| Record | Contents |
|---|---|
| `config/training.json` | Input cloud, normalization, score support, loss, seed and extraction settings |
| `dataset/reference.json` | Independent reference mesh, transform and evaluation offset |
| `result/implicit_function/best.pt` | Selected SIREN checkpoint |
| `result/reconstruction/zero_mesh.npz` | Complete `360^3`, 10%-padded zero mesh |
| `result/reconstruction/stats.json` | Extraction domain and mesh statistics |
| `result/evaluation.json` | All evaluation metrics and their sampling settings |
| `result/summary.json` | Run summary with the selected checkpoint step and evaluation metrics |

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

The [comparison tables](summary/unified_bbox10/table.md) report results for
SGR and Diffusing Winding Gradients (DWG). The [DWG settings](summary/dwg_configurations/README.md)
list the parameters used for each dataset.
