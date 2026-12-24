## cifar100 (VIP)

Teacher: 82.91

| slice | with KD | without KD |
|---|---|---|
| s3 | 72.17 | – |

| strategy | members (min / mean / max) | ensemble | paper |
|---|---|---|---|
| filter | 54.12 / 67.20 / 72.04 | **75.12** ± 0.43 | 80.60 |
| filter with view | 43.93 / 65.27 / 72.04 | **75.22** ± 0.43 | – |
| crop | 62.99 / 66.83 / 69.90 | **73.47** ± 0.44 | 81.60 |
| crop with view | 58.73 / 66.44 / 70.14 | **73.23** ± 0.44 | – |
| imbalance | 66.85 / 68.02 / 69.50 | **74.46** ± 0.44 | 81.60 |
