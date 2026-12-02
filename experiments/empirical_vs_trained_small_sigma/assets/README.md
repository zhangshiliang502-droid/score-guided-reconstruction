# Additional real-shape experiment inputs

The root `datasets/` directory contains Bunny's input cloud and reference
mesh and Flower's input cloud. Repeating the Gargoyle and Flower runs requires
the additional files below. The [experiment protocol](../results/real_shapes/protocol.json)
lists the files used in the reported runs.

## Gargoyle oriented scan

The experiment uses the oriented Gargoyle scan distributed by the
NeuralPull-Pytorch project. From the repository root, download it under the
name expected by the launcher:

```bash
curl -L \
  https://raw.githubusercontent.com/mabaorui/NeuralPull-Pytorch/master/data/gargoyle.ply \
  -o experiments/empirical_vs_trained_small_sigma/assets/gargoyle_with_normals.ply
```

Expected SHA-256:

```text
78bb925be84a1eced067eb21f4020417731b42c6256b21e86711ce54ee2c9b67
```

Set `GARGOYLE_SURFACE=/absolute/path/to/gargoyle.ply` to use a copy stored
elsewhere.

## Gargoyle normalization point cloud

The run uses a separate 100,000-point CSV to compute the mean and maximum
centered radius. Set `GARGOYLE_POINT_CLOUD` to that CSV in addition to
downloading the oriented scan.

Expected SHA-256:

```text
cf7881065823ec0ec16ce17c46b98887d15eeb10755df43792a95a2bf5394efa
```

The repository includes the Gargoyle results for inspection. Repeating the
run requires the CSV matching this hash, for which there is no download link
here. To run with bundled inputs, set `DATASETS=bunny`.

## Flower reference mesh

Set `FLOWER_SURFACE` to the NPZ reference mesh used for the retained experiment.
Its expected SHA-256 is:

```text
274b9b53b08f3b772a555fe7138064dc1dff4c85d636012e4303f5cf9553f83c
```

The bundled Flower reference mesh has a different SHA-256 hash. Set
`FLOWER_SURFACE` to that mesh for a new run. Repeating the reported run
requires the mesh matching the hash above, for which there is no download
link here.

Source attribution and applicable upstream terms remain required for all
external geometry.
