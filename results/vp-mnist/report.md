## mnist

10000 test images; sampling error of the ensemble ±0.07 points (one standard error).

| model | top-1 | paper | difference | top-2 |
|---|---|---|---|---|
| MobileNetV2 | 99.51 | 99.37 | +0.14 | 99.90 |
| v1 | 99.36 | 99.38 | -0.02 | 99.95 |
| v2 | 99.36 | 99.41 | -0.05 | 99.92 |
| v3 | 99.42 | 99.41 | +0.01 | 99.94 |
| v4 | 99.37 | 99.42 | -0.05 | 99.88 |
| v5 | 99.43 | 99.46 | -0.03 | 99.95 |
| **all variants, k=2** | **99.54** | – | – | 99.95 |

Compression (Fig. 5):

| k | bytes per node | top-1 | paper | top2 | top2, ties counted as hits |
|---|---|---|---|---|---|
| 1 | 1 | 99.51 | – | 99.72 | 99.97 |
| 2 | 10 | 99.54 | – | 99.95 | 99.95 |
| 5 | 25 | 99.54 | – | 99.97 | 99.97 |
| 10 | 40 | 99.54 | – | 99.97 | 99.97 |

Leaving one variant out (Fig. 7):

| without | top-1 | change |
|---|---|---|
| v1 | 99.51 | -0.03 |
| v2 | 99.49 | -0.05 |
| v3 | 99.51 | -0.03 |
| v4 | 99.56 | +0.02 |
| v5 | 99.45 | -0.09 |

Variants still alive (Section IV-G):

| alive | mean top-1 | worst case | best case |
|---|---|---|---|
| 1 | 99.39 | 99.36 | 99.43 |
| 2 | 99.46 | 99.39 | 99.51 |
| 3 | 99.50 | 99.44 | 99.55 |
| 4 | 99.50 | 99.45 | 99.56 |
| 5 | 99.54 | 99.54 | 99.54 |
