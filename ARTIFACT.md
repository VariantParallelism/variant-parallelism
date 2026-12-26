# Artifact guide

How to reproduce the measurements of both papers with this repository. The artifact was not part of an artifact
evaluation. It is a rewrite of the original code, and [docs/reproduction.md](docs/reproduction.md) lists every
difference.

## Requirements

| | check the setup | redraw the figures | full run |
|---|---|---|---|
| hardware | x86_64, no GPU needed | any computer | at least one NVIDIA GPU with 9 GB and 12 GB of RAM; we used two GPUs with 46 GB each, 40 cores, 128 GB of RAM |
| software | Python 3.12 or Docker | Python 3.12 or Docker | Python 3.12 or Docker, plus a driver for CUDA 12 |
| data | CIFAR-10, downloaded | none | up to 25 GB per dataset, downloaded; ImageNet on request |
| time | minutes | about a minute | about 12 hours for VP, 6 hours for VIP |

[docs/datasets.md](docs/datasets.md) lists the size of each dataset and how to add ImageNet.

## Steps

1. **Check the setup.** `./reproduce.sh vp --quick` and `./reproduce.sh vip --quick` run every stage for a few
   steps. The accuracies of a quick run mean nothing.
2. **Run a paper.** `./reproduce.sh vp` or `./reproduce.sh vip`. Start the command again after an interruption,
   and it continues.
3. **Compare.** Figures and `tables.md` appear in `runs/figures/`, with the published values next to the
   measured ones. Our own are in [figures/](figures/) and [results/](results/).

To redraw our figures without training: `vp figures vp --runs results --out my-figures`, or `vip` in place of
the second `vp`. These commands also work in a container, see [docs/docker.md](docs/docker.md).

## Which output belongs to what

| paper | output | content |
|---|---|---|
| VP Fig. 5 | `figures/vp/fig5` | accuracy when each variant sends its top k classes |
| VP Fig. 6 | `figures/vp/fig6` | accuracy and average MACs per device |
| VP Fig. 7 | `figures/vp/fig7` | accuracy when devices fail |
| VP Tables II, V, VI | `figures/vp/tables.md` | model sizes, single models, latency |
| VIP Fig. 1 | `figures/vip/fig1` | slices of ResNet50, with and without distillation |
| VIP Fig. 2, 3 | `figures/vip/fig2`, `fig3` | filter and crop ensembles, CIFAR-10 and CIFAR-100 |
| VIP Fig. 4 | `figures/vip/fig4` | filter and crop ensembles, ImageNet, **not run** |
| VIP Fig. 5 | `figures/vip/fig5` | variants trained with class imbalance |
| VIP Table I | `figures/vip/tables.md` | model sizes |

Not from the papers: `results/faults-imagenet.json` (`scripts/fault_tolerance.py`) and
`results/quantization.json` (`scripts/quantization_accuracy.py`).

## What does not reproduce

* **VIP on CIFAR-100** is 5 to 8 points below the paper.
* **VP against its baseline.** Our MobileNetV2 is stronger than in the paper, so the combined variants do not
  beat it on CIFAR-10.
* **Top-m accuracy for k = 1** in the VP paper counts classes tied at zero as hits. The reports show both ways
  of counting.
* **VIP Fig. 4** was not run.
* **Latency** depends on the machine. Compare ratios, not milliseconds.

The VIP paper does not state the input size and the learning rate of the teacher. We chose both by comparing
with the published numbers, so those results are no independent confirmation. All numbers come from one training
run per dataset.

## Untested

* the GPU path of the container
* the runtime on separate devices
* full training on ImageNet
