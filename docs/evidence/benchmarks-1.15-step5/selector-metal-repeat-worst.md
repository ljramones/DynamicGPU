cases 164 over1.15 0 over1.10 2
| Section | m×n×k b layout | AUTO picked | Fastest forced | AUTO GPU µs | Fastest µs | Regret | Same-kernel forced µs | AUTO/same | Wall regret |
| decode-grid | 16×4096×4096 b1 B^T | SMALL | SKINNY | 386.8 | 340.6 | 1.136 | 391.5 | 0.988 | 1.136 |
| decode-grid | 16×11008×4096 b1 B^T | SIMDGROUP_MATRIX | SKINNY | 931.1 | 842.2 | 1.106 | 928.0 | 1.003 | 1.108 |
| rows-check | 5×3456×4096 b1 B | SMALL | SKINNY | 326.4 | 298.4 | 1.094 | 318.1 | 1.026 | 1.093 |
| rows-check | 5×11008×4096 b1 B | SMALL | SKINNY | 963.0 | 884.7 | 1.088 | 964.4 | 0.999 | 1.087 |
| rows-check | 5×4096×4096 b1 B | SMALL | SKINNY | 368.9 | 344.2 | 1.072 | 368.3 | 1.002 | 1.070 |
| rows-check | 3×11008×4096 b1 B^T | SKINNY | SKINNY | 310.2 | 301.6 | 1.028 | 301.6 | 1.028 | 1.031 |
| sweep | 32×32×128 b1024 B^T | SMALL | SMALL | 134.8 | 131.2 | 1.028 | 131.2 | 1.028 | 1.033 |
| rows-check | 6×3456×4096 b1 B | SMALL | SMALL | 318.9 | 311.8 | 1.023 | 311.8 | 1.023 | 1.026 |
| decode-grid | 16×4096×11008 b1 B | SMALL | SMALL | 961.7 | 944.0 | 1.019 | 944.0 | 1.019 | 1.020 |
| selector | 4×16×8192 b1 B^T | SKINNY | SKINNY | 31.9 | 31.3 | 1.019 | 31.3 | 1.019 | 1.057 |
| sweep | 16×4096×4096 b1 B^T | SMALL | SKINNY | 315.5 | 309.7 | 1.019 | 315.1 | 1.001 | 1.024 |
| selector | 4×32×2048 b1 B^T | SKINNY | SKINNY | 13.6 | 13.4 | 1.018 | 13.4 | 1.018 | 1.082 |
