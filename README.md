<p align="center">
  <a href="https://variantparallelism.github.io"><img src="https://img.shields.io/badge/Project%20page-variantparallelism.github.io-00776a" alt="Project page"></a>
  <a href="https://doi.org/10.1109/JIOT.2023.3285877"><img src="https://img.shields.io/badge/VP-IEEE%20Internet%20of%20Things%20Journal%202024-00776a" alt="VP paper"></a>
  <a href="https://doi.org/10.1109/GCWkshps68340.2025.11590858"><img src="https://img.shields.io/badge/VIP-Globecom%202025-00776a" alt="VIP paper"></a>
  <a href="https://github.com/VariantParallelism/demo"><img src="https://img.shields.io/badge/Live%20demo-VariantParallelism%2Fdemo-00776a" alt="Live demo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Licence-Apache--2.0-00776a" alt="Licence"></a>
</p>

# Variant Parallelism

Fast distributed neural network inference for edge and IoT devices that keeps answering when devices fail.

Instead of cutting one network into pieces, every device runs a complete, lightweight *variant* of a base
model. The devices see the same input, each sends back its top k classes in only a few bytes, and a requester
combines whatever arrives before a deadline. The combined accuracy is comparable to the base model, while a
single variant runs up to 13 times faster. One answer is enough for a prediction, and more answers make it more
accurate.

This repository contains the code for two papers and a runtime for real devices:

* **VP**: Navidreza Asadi, Maziar Goudarzi, *Variant Parallelism: Lightweight Deep Convolutional Models for
  Distributed Inference on IoT Devices*, IEEE Internet of Things Journal 11(1), 2024.
  [doi:10.1109/JIOT.2023.3285877](https://doi.org/10.1109/JIOT.2023.3285877)
* **VIP**: Navidreza Asadi, Sagnik Dutta, Wolfgang Kellerer, *Variant Generation and Diversity Strategies for Enhanced
  Variant Parallelism in Edge AI*, IEEE Globecom Workshops 2025.
  [doi:10.1109/GCWkshps68340.2025.11590858](https://doi.org/10.1109/GCWkshps68340.2025.11590858)

It is a rewrite for current TensorFlow and Keras 3, not the code the papers were produced with.
[docs/reproduction.md](docs/reproduction.md) lists every difference, and errors found in the papers.

## Minimum requirements

| | hardware | software |
|---|---|---|
| run a variant on a device | 64-bit CPU, 100 MB of free memory | Linux or macOS, Python 3.10 or Docker |
| redraw the figures from our results | any computer | Python 3.12 or Docker |
| train and reproduce | x86_64, one NVIDIA GPU with 9 GB, 12 GB of RAM, up to 25 GB of disk space per dataset | Linux, Python 3.12 or Docker, a driver for CUDA 12 |

These values are for one training job at a time. We trained on a larger machine, see [ARTIFACT.md](ARTIFACT.md).

## Install

```bash
git clone https://github.com/VariantParallelism/variant-parallelism && cd variant-parallelism
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[train,gpu,worker,dev]"   # training machine; leave out `gpu` without an NVIDIA GPU
pip install -e ".[worker]"                 # edge device: NumPy and LiteRT only
```

## Quick start

```bash
export VP_DATA=~/data                      # datasets are downloaded here
vp train configs/vp/cifar10.yaml           # five variants, trained together
vp evaluate runs/vp-cifar10                # writes report.md and report.json
vp export runs/vp-cifar10                  # TFLite models and manifest.json
vp samples cifar10 --out samples.npz
scripts/local_cluster.sh runs/vp-cifar10/tflite-dynamic/manifest.json samples.npz
```

The last line starts one worker process per variant on this machine. To use Raspberry Pis, Jetsons or
other computers instead, run `vp worker` on each and follow [docs/devices.md](docs/devices.md).

## Reproduce the papers

[ARTIFACT.md](ARTIFACT.md) lists requirements, steps, and which output belongs to which figure or table.

One command per paper downloads the datasets, trains and evaluates all models, measures latency and
draws every figure and table that contains measurements:

```bash
./reproduce.sh vp       # Variant Parallelism: Fig. 5-7, Tables II, V, VI
./reproduce.sh vip      # VIP: Fig. 1-5, Table I
```

or in a container, with nothing else installed:

```bash
docker run --rm --gpus all --shm-size 8g --user "$(id -u):$(id -g)" \
  -v "$PWD/vp-data:/data" -v "$PWD/vp-runs:/runs" ghcr.io/variantparallelism/artifact vp
```

Figures appear in `runs/figures/`. An interrupted run continues when started again.

| | VP | VIP |
|---|---|---|
| check that everything runs | `./reproduce.sh vp --quick`, minutes | `./reproduce.sh vip --quick`, minutes |
| full run on a machine with two GPUs (46 GB each) | about 12 hours | about 6 hours |
| redraw from our results, no GPU | `vp figures vp --runs results` | `vp figures vip --runs results` |

A smaller GPU works but takes longer; the number of parallel jobs adapts to its memory. ImageNet must be
requested separately, and without it the ImageNet panels stay empty: see
[docs/datasets.md](docs/datasets.md). Containers: [docs/docker.md](docs/docker.md).

## Results

Top-1 accuracy in percent, one training run per dataset. Full reports are in [results/](results/), figures in
[figures/](figures/).

**VP**, all variants combined, each sending its top k = 2 classes (paper values in brackets):

| dataset | variants | combined | MobileNetV2 baseline |
|---|---|---|---|
| CIFAR-10 | 5 | 95.8 (95.7) | 96.7 (95.2) |
| CIFAR-100 | 5 | 80.2 (79.9) | 82.6 (80.5) |
| Food-101 | 7 | 79.8 (77.6) | 82.1 (79.7) |
| MNIST | 5 | 99.5 (not reported) | 99.5 (99.4) |
| Fashion-MNIST | 5 | 95.7 (not reported) | 95.6 (94.4) |
| SVHN | 5 | 96.9 (not reported) | 96.6 (95.5) |
| ImageNet, weights of March 2023 | 7 | 69.5 (69.0) | 71.3 (67.5) |

The ImageNet baseline of 71.3 is the value that [Keras](https://keras.io/api/applications/) publishes for its own
MobileNetV2 weights. We neither trained nor evaluated this model, so its preprocessing can differ from ours.

The combined accuracy matches or exceeds the paper. The baselines we trained are also stronger, so on CIFAR-10
the variants do not beat the baseline here, although they do in the paper.

**VIP**, ensembles of students cut from ResNet50 at V3:

| dataset | teacher | filter | crop | class imbalance |
|---|---|---|---|---|
| CIFAR-10 | 96.1 (95.4) | 92.9 (90.8) | 92.0 (90.9) | 92.8 (90.0) |
| CIFAR-100 | 82.9 (83.6) | 75.1 (80.6) | 73.5 (81.6) | 74.5 (81.6) |

**VIP on CIFAR-100 is not reproduced**: the ensembles are 5 to 8 points below the paper. See
[docs/reproduction.md](docs/reproduction.md#open-gap-cifar-100-students).
On CIFAR-10 the ensembles exceed it, and distillation helps at every slice size, as in Fig. 1.

**Exported models** (LiteRT). Latency is for Food-101 on one CPU core of a server, not on an edge
device; combined accuracy is for k = 2 on the full test sets:

| | float32 | dynamic (default) | int8 |
|---|---|---|---|
| CIFAR-10, combined | 95.8 | 95.8 | 95.7 |
| CIFAR-100, combined | 80.2 | 80.1 | 79.0 |
| Food-101, combined | 79.5 | 79.5 | 79.4 |
| size of v1 to v7 | 1.3–1.6 MB | 0.5–0.6 MB | 0.5–0.6 MB |
| latency of v1 to v7 | 0.5–3.8 ms | 0.7–7.2 ms | 0.4–3.3 ms |
| latency of MobileNetV2 | 6.0 ms | 16.6 ms | 3.9 ms |

Accuracy of every single model is in `results/quantization.json`
(`scripts/quantization_accuracy.py`).

Latency relative to MobileNetV2 matches Table VI: V1 to V6 are 12.8 to 2.4 times faster (float32), in the
paper 13.2 to 2.5 times.

![Accuracy for different k, reproduced and published](figures/vp/fig5.png)

The dashed lines explain the high top-m accuracy at k = 1 in the paper: it counts classes tied at zero as
hits.

The multi-device runtime has been tested with separate processes and with containers on a single machine, not
yet on separate devices.

## Layout

```
src/variant_parallelism/
  variants.py, aggregate.py    variant definitions; compression, scaling, aggregation (NumPy)
  models.py, train.py          VP networks and joint training
  vip.py                       VIP: slicing, distillation, diversity strategies
  predict.py, report.py        cached predictions; tables of both papers
  export.py                    TFLite export, checked against Keras
  legacy.py                    imports the original 2021-2023 checkpoints
  runtime/                     wire protocol, worker, requester
  figures.py                   figures and tables
configs/                       one YAML file per experiment
docker/                        images and a containerised cluster
reproduce.sh                   one command per paper
```

Offline evaluation and the requester share `aggregate.py`, so reported accuracy is what a cluster delivers.
Run the tests with `pytest`.

## Licence and citation

Code and trained models are released under the [Apache License 2.0](LICENSE). The datasets have their own terms.

```bibtex
@article{asadi2024variant,
  author  = {Asadi, Navidreza and Goudarzi, Maziar},
  title   = {Variant Parallelism: Lightweight Deep Convolutional Models for Distributed Inference on {IoT} Devices},
  journal = {IEEE Internet of Things Journal},
  volume  = {11}, number = {1}, pages = {345--352}, year = {2024},
  doi     = {10.1109/JIOT.2023.3285877}
}
@inproceedings{asadi2025vip,
  author    = {Asadi, Navidreza and Dutta, Sagnik and Kellerer, Wolfgang},
  title     = {Variant Generation and Diversity Strategies for Enhanced Variant Parallelism in Edge {AI}},
  booktitle = {2025 IEEE Globecom Workshops (GC Wkshps)},
  pages     = {2277--2283}, year = {2025},
  doi       = {10.1109/GCWkshps68340.2025.11590858}
}
```
