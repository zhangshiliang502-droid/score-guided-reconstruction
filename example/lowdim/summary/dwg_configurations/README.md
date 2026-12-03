<a id="dwg-configurations-for-the-unified-10-comparison"></a>

# DWG settings for 3D reconstruction with 10% bounding-box padding

Each row of [configurations.csv](configurations.csv) lists the Diffusing
Winding Gradients (DWG) settings for one dataset. The configuration ID
encodes the initialization, sample count and octree depth.

```text
dwg-<initialization>-<sample-count>-d<octree-depth>[-<distinguishing-option>]
```

`gm` and `random` specify Gauss-map and random initialization, respectively.
The suffixes `l10` and `l50` distinguish the recorded lambda values. The
`area` suffix marks runs that computed area weights.

## Field definitions

| Field | Meaning |
|---|---|
| `dataset` | Evaluation dataset |
| `configuration_id` | Public ID for this set of DWG parameters |
| `sample_count` | Number of input samples supplied to DWG |
| `initialization` | Gauss-map or random initialization |
| `input_normal_mode` | DWG `--in_normal` value (`0`: random, `3`: Gauss map) |
| `max_octree_depth` | DWG `--max_depth` value |
| `iteration_grid_resolution` | Marching-cubes resolution used during iteration |
| `final_grid_resolution` | Grid resolution used to extract the saved mesh |
| `iterations` | Number of DWG iterations |
| `use_radii` | Whether DWG screening radii are enabled |
| `knn_neighbors` | Main neighborhood size |
| `final_knn_neighbors` | Neighborhood size for final extraction |
| `normal_knn_neighbors` | Neighborhood size used for normals |
| `lambda_parameter` | Lambda value recorded by the experiment wrapper |
| `compute_area_weights` | Whether DWG area weights are computed |
| `output_mode` | DWG output mode (`1`: mesh) |
| `bbox_padding_fraction_per_side` | Fractional padding on each bounding-box side |

All retained meshes use a final resolution of 360 and 10% padding on each
side of the corresponding input bounding box. The comparison uses an
external DWG implementation.
