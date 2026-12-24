## svhn

26032 test images; sampling error of the ensemble ±0.11 points (one standard error).

| model | top-1 | paper | difference | top-2 |
|---|---|---|---|---|
| MobileNetV2 | 96.64 | 95.52 | +1.12 | 98.56 |
| v1 | 95.24 | 93.81 | +1.43 | 98.13 |
| v2 | 95.71 | 95.16 | +0.55 | 98.35 |
| v3 | 95.77 | 95.34 | +0.43 | 98.32 |
| v4 | 95.96 | 95.89 | +0.07 | 98.39 |
| v5 | 95.93 | 95.91 | +0.02 | 98.44 |
| **all variants, k=2** | **96.93** | – | – | 98.87 |

Compression (Fig. 5):

| k | bytes per node | top-1 | paper | top2 | top2, ties counted as hits |
|---|---|---|---|---|---|
| 1 | 1 | 96.86 | – | 98.30 | 99.27 |
| 2 | 10 | 96.93 | – | 98.87 | 98.87 |
| 5 | 25 | 96.94 | – | 98.85 | 98.85 |
| 10 | 40 | 96.95 | – | 98.85 | 98.85 |

Leaving one variant out (Fig. 7):

| without | top-1 | change |
|---|---|---|
| v1 | 96.87 | -0.07 |
| v2 | 96.83 | -0.10 |
| v3 | 96.87 | -0.06 |
| v4 | 96.83 | -0.10 |
| v5 | 96.80 | -0.13 |

Variants still alive (Section IV-G):

| alive | mean top-1 | worst case | best case |
|---|---|---|---|
| 1 | 95.72 | 95.24 | 95.96 |
| 2 | 96.42 | 96.27 | 96.59 |
| 3 | 96.70 | 96.64 | 96.78 |
| 4 | 96.84 | 96.80 | 96.87 |
| 5 | 96.93 | 96.93 | 96.93 |
