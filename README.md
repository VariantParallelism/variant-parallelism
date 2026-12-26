<p align="center">
  <a href="https://variantparallelism.github.io"><img src="https://img.shields.io/badge/Project%20page-variantparallelism.github.io-00776a" alt="Project page"></a>
  <a href="https://github.com/VariantParallelism/demo"><img src="https://img.shields.io/badge/Live%20demo-VariantParallelism%2Fdemo-00776a" alt="Live demo"></a>
  <a href="https://doi.org/10.1109/JIOT.2023.3285877"><img src="https://img.shields.io/badge/VP-IEEE%20Internet%20of%20Things%20Journal%202024-00776a" alt="VP paper"></a>
  <a href="https://doi.org/10.1109/GCWkshps68340.2025.11590858"><img src="https://img.shields.io/badge/VIP-Globecom%202025-00776a" alt="VIP paper"></a>
  <br>
  <a href="ARTIFACT.md"><img src="https://img.shields.io/badge/Artifact-available-1C39BB" alt="Artifact available"></a>
  <a href="ARTIFACT.md"><img src="https://img.shields.io/badge/Artifact-functional%2C%20tested%20by%20us-00A693" alt="Artifact functional, tested by us"></a>
  <a href="ARTIFACT.md"><img src="https://img.shields.io/badge/VP%20results-reproduced%20by%20us-CA910D" alt="VP results reproduced by us"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Licence-Apache--2.0-00776a" alt="Licence"></a>
</p>

# Variant Parallelism

> **Variant Parallelism: Lightweight Deep Convolutional Models for Distributed Inference on IoT Devices**<br>
> Navidreza Asadi, Maziar Goudarzi<br>
> IEEE Internet of Things Journal 2024 | [Paper](https://doi.org/10.1109/JIOT.2023.3285877) | [arXiv](https://arxiv.org/abs/2210.08376) | [Project page](https://variantparallelism.github.io)

> **Variant Generation and Diversity Strategies for Enhanced Variant Parallelism in Edge AI**<br>
> Navidreza Asadi, Sagnik Dutta, Wolfgang Kellerer<br>
> IEEE Globecom Workshops 2025 | [Paper](https://doi.org/10.1109/GCWkshps68340.2025.11590858) | [Project page](https://variantparallelism.github.io)

Fast distributed inference that keeps answering when devices fail. Each device runs a complete, lightweight variant of
a neural network, and a requester combines the answers that arrive in time.

<details><summary>Abstract, VP</summary>

Two major techniques are commonly used to meet real-time inference limitations when distributing models across resource-constrained IoT devices: 1) model parallelism (MP) and 2) class parallelism (CP). In MP, transmitting bulky intermediate data (orders of magnitude larger than input) between devices imposes huge communication overhead. Although CP solves this problem, it has limitations on the number of submodels. In addition, both solutions are fault intolerant, an issue when deployed on edge devices. We propose variant parallelism (VP), an ensemble-based deep learning distribution method where different variants of a main model are generated and can be deployed on separate machines. We design a family of lighter models around the original model, and train them simultaneously to improve accuracy over single models. Our experimental results on six common mid-sized object recognition data sets demonstrate that our models can have 5.8× – 7.1× fewer parameters, 4.3× – 31× fewer multiply accumulations (MACs), and 2.5× – 13.2× less response time on atomic inputs compared to MobileNetV2 while achieving comparable or higher accuracy. Our technique easily generates several variants of the base architecture. Each variant returns only 2k outputs (1 ≤ k ≤ #classes/2), representing Top-k classes, instead of tons of floating point values required in MP. Since each variant provides a full-class prediction, our approach maintains higher availability compared with MP and CP in presence of failure.

</details>
<details><summary>Abstract, VIP</summary>

Serving deep learning models on IoT edge devices faces considerable challenges because of their restricted computational capabilities. Variant Parallelism (VP) mitigates this by distributing lightweight model variants, but has two main limitations: (i) variant generation typically lacks a systematic approach to ensure diversity, and (ii) ensembles composed of identical-sized variants underperform compared to heterogeneous ensembles. To address these issues, we propose Variant-Improved Parallelism (VIP), which advances VP through two main innovations. First, VIP introduces a structured variant generation pipeline that leverages knowledge distillation and targeted model slicing to efficiently produce diverse variants. Second, it employs diversity-inducing methods, such as data augmentation and class-imbalanced training, to enable effective homogeneous ensembles, expanding VP’s utility in environments with similar device capabilities. Experiments on ResNet50 with CIFAR10, CIFAR100, and ImageNet-1K demonstrate that VIP achieves consistent accuracy gains of up to 10%, while preserving VP’s advantages in fault tolerance and communication efficiency, supporting scalable and adaptive edge AI deployments.

</details>

## Reproduce

```bash
git clone https://github.com/VariantParallelism/variant-parallelism && cd variant-parallelism
./reproduce.sh vp --quick     # check the setup, minutes
./reproduce.sh vp             # VP, about 12 hours on two GPUs
./reproduce.sh vip            # VIP, about 6 hours
```

This needs Linux on x86_64, Python 3.12, and an NVIDIA GPU with 9 GB. More in [ARTIFACT.md](ARTIFACT.md).

## Train and run your own

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[train,gpu,worker]"       # without an NVIDIA GPU, leave out `gpu`
export VP_DATA=~/data
vp train configs/vp/cifar10.yaml
vp evaluate runs/vp-cifar10
vp export runs/vp-cifar10                  # TFLite models
vp samples cifar10 --out samples.npz
scripts/local_cluster.sh runs/vp-cifar10/tflite-dynamic/manifest.json samples.npz
```

The last line runs every variant as a process on your machine. For real devices, see [docs/devices.md](docs/devices.md).

## Results

Top-1 accuracy in percent, with the value of the paper in brackets.

| VP | variants | combined | MobileNetV2 |
|---|---|---|---|
| CIFAR-10 | 5 | 95.8 (95.7) | 96.7 (95.2) |
| CIFAR-100 | 5 | 80.2 (79.9) | 82.6 (80.5) |
| Food-101 | 7 | 79.8 (77.6) | 82.1 (79.7) |
| MNIST | 5 | 99.5 | 99.5 (99.4) |
| Fashion-MNIST | 5 | 95.7 | 95.6 (94.4) |
| SVHN | 5 | 96.9 | 96.6 (95.5) |
| ImageNet | 7 | 69.5 (69.0) | 71.3 by [Keras](https://keras.io/api/applications/) (67.5) |

| VIP | teacher | filter | crop | class imbalance |
|---|---|---|---|---|
| CIFAR-10 | 96.1 (95.4) | 92.9 (90.8) | 92.0 (90.9) | 92.8 (90.0) |
| CIFAR-100 | 82.9 (83.6) | 75.1 (80.6) | 73.5 (81.6) | 74.5 (81.6) |

On one CPU core, V1 to V6 are 12.8 to 2.4 times faster than MobileNetV2 (paper: 13.2 to 2.5). This code is a rewrite,
and [docs/reproduction.md](docs/reproduction.md) explains where it differs from the papers.

## Citation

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

Code and trained models: [Apache License 2.0](LICENSE).
