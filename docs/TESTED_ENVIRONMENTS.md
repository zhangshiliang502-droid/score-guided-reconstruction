# Supported and validation environments

## Production target

| Component | Requirement |
|---|---|
| Host | 64-bit Linux compute server |
| Python | 3.10–3.12 |
| Accelerator | NVIDIA CUDA-capable GPU for full experiments |
| PyTorch | `>=2.1,<3.0`, built for a CUDA runtime supported by the driver |
| Scientific stack | Versions constrained by `requirements.txt` or `environment.yml` |

Check the driver version and whether PyTorch can see the GPU before a run.

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The NVIDIA driver, CUDA runtime and PyTorch build must be mutually compatible.

## CI validation matrix

The small-noise experiment's reporting dependencies, pandas and Matplotlib,
are specified in
`experiments/empirical_vs_trained_small_sigma/requirements.txt`.

GitHub Actions installs the method and reporting dependencies, validates the
source tree and runs the unit tests on Ubuntu with Python 3.10, 3.11 and 3.12.
The Python 3.11 job also runs a short end-to-end CPU training test. The jobs
use a source checkout with Git LFS downloads disabled.

Run these checks on the target server as well.

```bash
python tools/validate_release.py --profile source
python -m unittest discover -s tests -v
python tools/smoke_test_lowdim.py
python tools/reproduce_highdim.py --examples all --dry-run
```

A passing workflow covers that commit on hosted Ubuntu. Measuring production
CUDA performance requires a separate GPU run. For the paper's numerical
results and configurations, see [example/](../example/README.md).
