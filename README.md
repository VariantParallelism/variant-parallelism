# Variant Parallelism

Distributed inference for small devices that keeps working when devices fail.

Instead of cutting one network into pieces, every device runs a complete, lightweight *variant* of it.
The devices see the same input, each sends back its top-k classes (10 bytes for k = 2), and a master
combines whatever arrives before a deadline. One answer is enough for a prediction; more answers make
it more accurate.

This repository contains the code for two papers and a runtime for real devices:

* **VP**: N. Asadi, M. Goudarzi, *Variant Parallelism: Lightweight Deep Convolutional Models for
  Distributed Inference on IoT Devices*, IEEE Internet of Things Journal 11(1), 2024.
  [doi:10.1109/JIOT.2023.3285877](https://doi.org/10.1109/JIOT.2023.3285877)
* **VIP**: N. Asadi, S. Dutta, W. Kellerer, *Variant Generation and Diversity Strategies for Enhanced
  Variant Parallelism in Edge AI*, IEEE GLOBECOM 2025.

It is a rewrite for current TensorFlow and Keras 3, not the code the papers were produced with.
[docs/reproduction.md](docs/reproduction.md) lists every difference, and errors found in the papers.

## Install

```bash
git clone https://github.com/Scalable-DNN/variant-parallelism && cd variant-parallelism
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

```bash
python scripts/reproduce.py --gpus 0,1 --jobs-per-gpu 5
```

This trains and evaluates both papers on everything except ImageNet, and continues where it stopped
if interrupted. Each `report.md` puts our numbers next to the published ones:

| paper | content | command |
|---|---|---|
| VP Table V, Fig. 5–7, Section IV-G | accuracy, top-k compression, all combinations, leave-one-out, failures | `vp evaluate runs/vp-DATASET` |
| VP Table II | parameters and MACs | `manifest.json`, `tests/test_models.py` |
| VP Table VI | latency on a device | `vp export RUN`, then `vp bench manifest.json` |
| VIP Fig. 1–3, 5 | slices, diversity strategies, effect of distillation | `vp evaluate runs/vip-DATASET` |

## Results

Top-1 accuracy in percent, one training run per dataset. Full reports are in [results/](results/).

**VP**, all variants combined, each sending its top 2 classes (paper values in brackets):

| dataset | variants | combined | MobileNetV2 baseline |
|---|---|---|---|
| CIFAR-10 | 5 | 95.8 (95.7) | 96.7 (95.2) |
| CIFAR-100 | 5 | 80.2 (79.9) | 82.6 (80.5) |
| Food-101 | 7 | 79.8 (77.6) | 82.1 (79.7) |
| MNIST | 5 | 99.5 (not reported) | 99.5 (99.4) |
| Fashion-MNIST | 5 | 95.7 (not reported) | 95.6 (94.4) |
| SVHN | 5 | 96.9 (not reported) | 96.6 (95.5) |
| ImageNet, weights of March 2023 | 7 | 69.5 (69.0) | not evaluated |

The combined accuracy matches or exceeds the paper. Our baselines are also stronger, so on CIFAR-10
the variants do not beat the baseline here, although they do in the paper.

**VIP**, ensembles of students cut from ResNet50 at V3:

| dataset | teacher | filter | crop | class imbalance |
|---|---|---|---|---|
| CIFAR-10 | 96.1 (95.4) | 92.9 (90.8) | 92.0 (90.9) | 92.8 (90.0) |
| CIFAR-100 | 82.9 (83.6) | 75.1 (80.6) | 73.5 (81.6) | 74.5 (81.6) |

**VIP on CIFAR-100 is not reproduced**: the ensembles are 5 to 8 points below the paper. See
[docs/reproduction.md](docs/reproduction.md#open-gap-cifar-100-students).
On CIFAR-10 the ensembles exceed it, and distillation helps at every slice size, as in Fig. 1.

**Exported models** (LiteRT). Latency is for Food-101 on one core of a Xeon Silver 4316, not on an edge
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

## Layout

```
src/variant_parallelism/
  variants.py, aggregate.py    variant definitions; compression, scaling, aggregation (NumPy)
  models.py, train.py          VP networks and joint training
  vip.py                       VIP: slicing, distillation, diversity strategies
  predict.py, report.py        cached predictions; tables of both papers
  export.py                    TFLite export, checked against Keras
  legacy.py                    imports the original 2021-2023 checkpoints
  runtime/                     wire protocol, worker, master
configs/                       one YAML file per experiment
```

Offline evaluation and the master share `aggregate.py`, so reported accuracy is what a cluster delivers.
Run the tests with `pytest`.
