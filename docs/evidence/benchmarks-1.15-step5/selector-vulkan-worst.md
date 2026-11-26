cases 164 over1.15 5 over1.10 5
| Section | m×n×k b layout | AUTO picked | Fastest forced | AUTO GPU µs | Fastest µs | Regret | Same-kernel forced µs | AUTO/same | Wall regret |
| rows-check | 5×11008×4096 b1 B | SMALL | SKINNY | 1363.9 | 1017.2 | 1.341 | 1357.5 | 1.005 | 1.335 |
| decode-grid | 16×11008×4096 b1 B^T | SMALL | SKINNY | 1417.7 | 1135.7 | 1.248 | 1417.1 | 1.000 | 1.246 |
| decode-grid | 16×4096×4096 b1 B^T | SMALL | SKINNY | 549.9 | 464.4 | 1.184 | 548.3 | 1.003 | 1.181 |
| rows-check | 5×4096×4096 b1 B | SMALL | SKINNY | 458.5 | 394.4 | 1.163 | 456.8 | 1.004 | 1.161 |
| rows-check | 6×11008×4096 b1 B | SMALL | SKINNY | 1460.8 | 1263.3 | 1.156 | 1466.2 | 0.996 | 1.153 |
| rows-check | 5×3456×4096 b1 B | SMALL | SKINNY | 413.8 | 379.7 | 1.090 | 408.8 | 1.012 | 1.091 |
| rows-check | 6×4096×4096 b1 B | SMALL | SKINNY | 521.2 | 487.8 | 1.068 | 521.5 | 0.999 | 1.069 |
| sweep | 32×4096×4096 b1 B | SMALL | TILED | 561.7 | 532.8 | 1.054 | 561.8 | 1.000 | 1.053 |
| sweep | 16×4096×4096 b1 B^T | SMALL | SKINNY | 331.5 | 315.3 | 1.051 | 332.2 | 0.998 | 1.053 |
| selector | 1×512×512 b1 B^T | SKINNY | SKINNY | 9.0 | 8.6 | 1.046 | 8.6 | 1.046 | 1.116 |
| sweep | 16×1024×1024 b1 B | SMALL | SMALL | 38.5 | 37.4 | 1.030 | 37.4 | 1.030 | 1.035 |
| sweep | 32×64×64 b512 B | TILED | SMALL | 80.8 | 78.6 | 1.028 | 80.5 | 1.003 | 1.043 |
