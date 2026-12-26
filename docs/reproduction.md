# Reproduction notes

## VP

The settings come from the paper and from the configuration files of our 2023 runs. We changed the following:

| 2023 code | here |
|---|---|
| all training images rotated, also at test time | half of the training images, none at test time |
| MixUp coefficients drawn once per run (a bug) | new ones for every batch |
| random dropout, crops and flips at test time, average of 20 runs | deterministic, centre crop |
| bicubic resizing in training, bilinear on the device | bilinear everywhere |

* **Baseline.** Our MobileNetV2 is 1.1 to 2.4 points better than in the paper, except on MNIST (+0.1). On CIFAR-10 it is
  therefore ahead of the combined variants (96.7 and 95.8), while the paper has it behind (95.2 and 95.7).
* **ImageNet.** We evaluate the weights of a run from March 2023, which is close to the run in the paper, but not
  identical. The baseline of 71.3 % is published by [Keras](https://keras.io/api/applications/). The paper has 67.5 %.

Corrections to the paper:

* **Fig. 5 e to h.** Top-m accuracy for k = 1 is too high, because classes tied at zero count as hits. Our reports show
  both ways of counting, and our Fig. 5 counts like the paper. Top-1 is not affected in practice.
* **Section III-D.** The code applies no softmax after decompression, and the numbers in Fig. 4 only fit without it.
* **Table I.** The input areas are wrong after the row with 32 × ρ²/16.
* **Eq. (3)** counts one byte per class index. ImageNet needs two.

## VIP

The original code was not available, so this is a new implementation from the text. The paper leaves these settings open:

| setting | our choice |
|---|---|
| slice layers | the `*_1_relu` layers that match Table I |
| distillation | α = 0.1, temperature 10 |
| filters | the four in Section IV-C and random saturation |
| crops | 6, 12, 15 and 20 %, from the centre and from a corner |
| teacher | 2 frozen epochs (1e-3), 10 fine-tuning epochs (3e-5), random flips |
| CIFAR input | 224 |

* **Fitted settings.** We chose the input size and the learning rate of the teacher by comparing CIFAR-100 test accuracy
  with the paper. These results are therefore no independent confirmation.
* **CIFAR-100.** The ensembles are 5 to 8 points below the paper (73.5 to 75.1 instead of 80.6 to 81.6), and the V3
  student reaches 72.2 instead of 76.8. Other settings for teacher and students did not close this gap.
* **Fig. 4** (ImageNet) was not run.

All numbers come from one training run per dataset.
