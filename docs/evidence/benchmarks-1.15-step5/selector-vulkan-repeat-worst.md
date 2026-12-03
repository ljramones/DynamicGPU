cases 164 over1.15 2 over1.10 4
| Section | m×n×k b layout | AUTO picked | Fastest forced | AUTO GPU µs | Fastest µs | Regret | Same-kernel forced µs | AUTO/same | Wall regret |
| decode-grid | 16×11008×4096 b1 B^T | SMALL | SKINNY | 1208.7 | 974.0 | 1.241 | 1204.8 | 1.003 | 1.238 |
| rows-check | 5×11008×4096 b1 B | SMALL | SKINNY | 952.8 | 804.7 | 1.184 | 957.5 | 0.995 | 1.183 |
| decode-grid | 16×4096×4096 b1 B^T | SMALL | SKINNY | 429.4 | 375.4 | 1.144 | 427.6 | 1.004 | 1.142 |
| rows-check | 5×4096×4096 b1 B | SMALL | SKINNY | 371.2 | 334.6 | 1.109 | 370.2 | 1.003 | 1.111 |
| rows-check | 5×3456×4096 b1 B | SMALL | SKINNY | 340.5 | 311.9 | 1.092 | 339.9 | 1.002 | 1.096 |
| sweep | 32×4096×4096 b1 B | SMALL | TILED | 665.9 | 626.1 | 1.064 | 665.8 | 1.000 | 1.065 |
| selector | 1×2048×512 b1 B^T | SKINNY | SKINNY | 15.1 | 14.4 | 1.051 | 14.4 | 1.051 | 1.088 |
| rows-check | 6×11008×4096 b1 B | SMALL | SKINNY | 1011.5 | 975.6 | 1.037 | 1010.2 | 1.001 | 1.037 |
| sweep | 16×4096×4096 b1 B^T | SMALL | SKINNY | 351.7 | 340.3 | 1.034 | 351.2 | 1.001 | 1.038 |
| sweep | 128×128×128 b1 B | SMALL | SMALL | 10.7 | 10.4 | 1.026 | 10.4 | 1.026 | 1.105 |
| sweep | 1×4096×4096 b1 B | SKINNY | SKINNY | 136.4 | 134.0 | 1.018 | 134.0 | 1.018 | 1.021 |
| selector | 4×32×2048 b1 B^T | SKINNY | SKINNY | 19.7 | 19.5 | 1.014 | 19.5 | 1.014 | 1.052 |
