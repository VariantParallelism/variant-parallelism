# Reproduction notes

What the two papers specify, what the original code did, and what this repository does. Results
are in [results/](../results/).

## Variant Parallelism (IEEE Internet of Things Journal 2024)

### Where the settings come from

| setting | source |
|---|---|
| variants V1–V7 and Vim1–Vim7 | Tables I and II; the MACs of every model match Table II (tested) |
| 30 frozen + 105 fine-tuning epochs, batch sizes | Section IV-B |
| learning rates and loss weights per phase | configuration file of a January 2023 CIFAR-10 run (95.57 % ensemble) |
| ImageNet schedule (75 epochs) | configuration file of the March 2023 run |
| α = 2 in Eq. (1) | comments in the old configuration; irrelevant within one family, where all widths are equal |

### Deliberate differences from the 2023 code

| 2023 code | here | why |
|---|---|---|
| Rotated every training image, also at test time | rotates half of the training images, none at test time | Rotation interpolates and blurs. Models that never saw a sharp image lose about 1 point on sharp ones (measured on four ImageNet variants, 10 000 images). |
| MixUp coefficients drawn once, reused for the whole run | new ones for every batch | a bug |
| Dropout, random crop and flips active at test time, results averaged over 20 runs | deterministic, centre crop | reproducible, and the same model is deployed |
| Bicubic resizing in training, bilinear when exported to TFLite | bilinear everywhere | trains what is deployed |
| Batch 512/128 in the recovered configuration file | 128/64 (Food-101: 128/32) | the paper's values |

Unchanged: the backbone's BatchNorm keeps its ImageNet statistics during fine-tuning.
The learning-rate decay watches *training* accuracy, so the test set is not used for training.

### Errors in the paper

* **Top-m accuracy for small k (Fig. 5 e–h).** The paper says that sending only the best class of
  each variant *improves* top-m accuracy, for example 99.32 % top-5 on CIFAR-100 with k = 1. This is
  an artefact. After compression most classes have a score of exactly 0, and TensorFlow's
  `in_top_k` counts every class tied at the m-th place as a hit, including classes that no variant
  predicted. Reports show both ways of counting. Top-1 is unaffected in practice.
* **Softmax after decompression (Section III-D).** The code did not do this, and the numbers in
  Fig. 4 only fit without it. We follow the code.
* **Table I, input column.** The first bottleneck runs at ρ/2 × ρ/2; the listed areas (ρ²/4, …) are
  correct up to the row with 32 × ρ²/16, after which they do not match MobileNetV2's strides.
* **Eq. (3)** counts one byte per class index. That is enough for 256 classes; ImageNet needs two.

### Stronger baseline

The MobileNetV2 baselines we trained score 1.1 to 2.4 points above Table V on every dataset except MNIST (+0.1).
On CIFAR-10 this reverses a conclusion: the paper has the combined variants ahead of the baseline
(95.7 against 95.2), here the baseline is ahead (96.7 against 95.8). On CIFAR-100 its lead grows from
0.6 to 2.4 points. We have not established why. Baseline and variants use the same schedule here.

### ImageNet

We did not run a baseline. The README quotes the 71.3 % that
[Keras](https://keras.io/api/applications/) publishes for its MobileNetV2 weights; the paper has 67.5 %.

Training needs about 1.28 M images × 75 epochs, so the reported numbers use the weights of the
March 2023 run, imported with `variant_parallelism.legacy` and evaluated with
`legacy_view: true` (the flips and rotations those models had built in). It is close to, but not
the same run as, the one in the paper.

## VIP (Globecom 2025)

The original code was not available. This is a new implementation of the text of the paper.

| not stated in the paper | choice here |
|---|---|
| slice layers | the `*_1_relu` layers that match the sizes in Table I (e.g. `conv5_block1_1_relu`: 9.12 M parameters, 34.8 MB) |
| input resolution for CIFAR | 224, chosen with the teacher's learning rate (see below) |
| α and temperature of the distillation loss | 0.1 and 10, the values of the Keras distillation example, whose loss has the same form |
| the five filters | the four named in Section IV-C plus random saturation (Section III-C) |
| the eight crops | 6, 12, 15 and 20 %, each from the centre and from a corner |
| teacher training | 2 frozen epochs (1e-3) and 10 fine-tuning epochs (3e-5), random flips; none for students |
| averaging logits (text) or probabilities (equation) | probabilities |

**Views at inference.** Fig. 2a has members with 47 % and 56 % next to others with 86 %. That is what
happens when a model is trained only on, say, rotated images and tested on upright ones. The
report therefore has two rows for filters and crops: without the view at inference, as the paper
seems to have done, and "with view", where each device applies its own fixed transform first.

### How input size and teacher learning rate were chosen

The paper states neither. We compared CIFAR-100 *test* accuracy with the paper's, so these settings
are fitted to the published numbers and are not an independent confirmation of them.

| input | teacher learning rate | teacher | V3 student |
|---|---|---|---|
| 128 | 1e-4 | 78.4 | 70.8 |
| 160 | 1e-4 | 79.1 | 70.9 |
| 224 | 1e-4 | 79.9 | 69.1 |
| 128 | 3e-5 | 80.5 | 72.4 |
| 224 | 1e-5 | 81.3 | 71.6 |
| **224** | **3e-5** | **82.9** | **72.2** |
| paper | | 83.6 | 76.8 |

With the same settings the CIFAR-10 teacher reaches 96.1 (paper: 95.4). An earlier CIFAR-10 run with
input 128 and 1e-4 is kept in `results/vip-cifar10-input128`.

### Open gap: CIFAR-100 students

The V3 student reaches 72.2 instead of 76.8 and the ensembles 73.5 to 75.1 instead of 80.6 to 81.6.
A better teacher hardly changes this: from 78.4 to 82.9 for the teacher, the ensembles moved by
-0.7 to +1.3 points. Changing what the paper leaves open for students did not help either (single runs):

| student setting (same teacher) | V3 |
|---|---|
| default: no flips, batch 128, α = 0.1, temperature 10 | 72.2 |
| flips, batch 64 | 72.1 |
| flips | 71.7 |
| flips, temperature 4 | 71.2 |
| α = 0.5 | 71.0 |
| temperature 4 | 69.0 |
| flips, temperature 2 | 67.4 |

On CIFAR-10 the V3 student is *above* the paper (87.7 against 82.3), so one shared change is unlikely
to fix both datasets. The original may have used other settings or another cut layer per dataset.

### ImageNet

Fig. 4 was not reproduced. The code exists (`configs/vip/imagenet.yaml`, `--imagenet train`) but was only
tested for a few steps. It uses the published Keras weights of ResNet50 as the teacher: they reach 70.8 on
the first 10 000 validation images, and the teacher in the paper has 70.5.
