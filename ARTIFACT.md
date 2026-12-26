# Artifact guide

| | check the setup | redraw the figures | full run |
|---|---|---|---|
| hardware | x86_64 | any computer | NVIDIA GPU with 9 GB, 12 GB of RAM |
| software | Python 3.12 or Docker | Python 3.12 or Docker | Python 3.12 or Docker, driver for CUDA 12 |
| disk space | 0.5 GB for CIFAR-10 | none | up to 25 GB per dataset |
| time | minutes | a minute | 12 hours for VP, 6 hours for VIP (two GPUs with 46 GB) |

## Steps

1. `./reproduce.sh vp --quick` checks the setup. Its accuracies mean nothing.
2. `./reproduce.sh vp` or `./reproduce.sh vip` runs a paper. After an interruption, start it again to continue.
3. Compare `runs/figures/` with our [figures/](figures/) and [results/](results/).

To redraw our figures without training, use `vp figures vp --runs results --out my-figures`. ImageNet has to be
[requested](docs/datasets.md). There are also [containers](docs/docker.md).

## Outputs

| paper | output |
|---|---|
| VP Fig. 5, 6, 7 | `figures/vp/fig5`, `fig6`, `fig7` |
| VP Tables II, V, VI | `figures/vp/tables.md` |
| VIP Fig. 1, 2, 3, 5 | `figures/vip/fig1`, `fig2`, `fig3`, `fig5` |
| VIP Fig. 4 (ImageNet) | only with `--imagenet train`, which we did not run |
| VIP Table I | `figures/vip/tables.md` |

## About the tags

The tags in the README describe our own checks. No committee has evaluated this artifact. We have not tested the GPU
path of the container, the runtime on separate devices, or full training on ImageNet.
