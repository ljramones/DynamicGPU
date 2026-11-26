cases 164 over1.15 1 over1.10 2
| Section | m×n×k b layout | AUTO picked | Fastest forced | AUTO GPU µs | Fastest µs | Regret | Same-kernel forced µs | AUTO/same | Wall regret |
| decode-grid | 16×4096×4096 b1 B^T | SMALL | SKINNY | 396.2 | 339.8 | 1.166 | 393.9 | 1.006 | 1.167 |
| decode-grid | 16×11008×4096 b1 B^T | SIMDGROUP_MATRIX | SKINNY | 973.4 | 884.1 | 1.101 | 965.5 | 1.008 | 1.100 |
| sweep | 16×4096×4096 b1 B^T | SMALL | SKINNY | 315.3 | 302.9 | 1.041 | 315.9 | 0.998 | 1.046 |
| rows-check | 5×4096×4096 b1 B | SMALL | SKINNY | 305.4 | 295.6 | 1.033 | 305.0 | 1.001 | 1.036 |
| selector | 1×2048×2048 b1 B^T | SKINNY | SKINNY | 17.7 | 17.4 | 1.021 | 17.4 | 1.021 | 1.066 |
| sweep | 32×64×64 b512 B | SIMDGROUP_MATRIX | SIMDGROUP_MATRIX | 54.8 | 53.7 | 1.019 | 53.7 | 1.019 | 1.038 |
| sweep | 1×1024×1024 b1 B | SKINNY | SKINNY | 21.1 | 20.8 | 1.018 | 20.8 | 1.018 | 1.049 |
| selector | 1×1024×2048 b1 B | SKINNY | SKINNY | 38.1 | 37.5 | 1.016 | 37.5 | 1.016 | 1.049 |
| decode-grid | 8×4096×11008 b1 B | SMALL | SMALL | 988.1 | 973.4 | 1.015 | 973.4 | 1.015 | 1.017 |
| sweep | 256×256×256 b1 B^T | SMALL | SMALL | 21.5 | 21.2 | 1.015 | 21.2 | 1.015 | 1.058 |
| sweep | 16×1024×1024 b1 B^T | SMALL | SMALL | 31.5 | 31.0 | 1.015 | 31.0 | 1.015 | 1.052 |
| selector | 1×1024×2048 b1 B^T | SKINNY | SKINNY | 6.2 | 6.1 | 1.013 | 6.1 | 1.013 | 1.169 |
