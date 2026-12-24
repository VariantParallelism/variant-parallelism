## fashion_mnist

10000 test images; sampling error of the ensemble ±0.20 points (one standard error).

| model | top-1 | paper | difference | top-2 |
|---|---|---|---|---|
| MobileNetV2 | 95.57 | 94.41 | +1.16 | 98.74 |
| v1 | 94.47 | 93.38 | +1.09 | 98.85 |
| v2 | 94.64 | 94.16 | +0.48 | 98.86 |
| v3 | 94.96 | 94.60 | +0.36 | 98.94 |
| v4 | 95.21 | 94.67 | +0.54 | 98.89 |
| v5 | 95.34 | 94.55 | +0.79 | 98.90 |
| **all variants, k=2** | **95.66** | – | – | 99.17 |

Compression (Fig. 5):

| k | bytes per node | top-1 | paper | top2 | top2, ties counted as hits |
|---|---|---|---|---|---|
| 1 | 1 | 95.69 | – | 97.56 | 99.49 |
| 2 | 10 | 95.66 | – | 99.17 | 99.17 |
| 5 | 25 | 95.69 | – | 99.17 | 99.17 |
| 10 | 40 | 95.69 | – | 99.17 | 99.17 |

Leaving one variant out (Fig. 7):

| without | top-1 | change |
|---|---|---|
| v1 | 95.68 | +0.02 |
| v2 | 95.77 | +0.11 |
| v3 | 95.59 | -0.07 |
| v4 | 95.60 | -0.06 |
| v5 | 95.62 | -0.04 |

Variants still alive (Section IV-G):

| alive | mean top-1 | worst case | best case |
|---|---|---|---|
| 1 | 94.92 | 94.47 | 95.34 |
| 2 | 95.40 | 94.98 | 95.58 |
| 3 | 95.60 | 95.47 | 95.73 |
| 4 | 95.65 | 95.59 | 95.77 |
| 5 | 95.66 | 95.66 | 95.66 |
