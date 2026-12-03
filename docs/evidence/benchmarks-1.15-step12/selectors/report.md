# Step 12 selector qualification on Apple M4 Max

The retained dense change affects two independent packed matrices with transposed B. The retained Q6_K changes affect short prompts with batch two or four. Across the discovery repeat and independent confirmation, **all 95 retained changes beat the previous forced choice in all 12 matched wall-time rounds**. These timings measure individual products on the 40-core M4 Max. Single-token Llama decode uses different shapes.

## What qualified

The production starting revision was `f379e1e`. The experimental forks were `d5a8c8e` (dense) and `bb9c2fd` (Q6_K). Commit `6e9f366` froze these candidates and the family rollback procedure before the independent timings. The final product commits are `77b9c5d` and `faac171`.

| Route family | Changed case/backend observations | Passing the paired wall gate | Median new / old wall time | Decision |
|---|---:|---:|---:|---|
| Dense, transposed B, batch two | 24 | 24 | 0.604 | Retain |
| Dense, transposed B, batch four | 8 | 6 | 0.921 | Roll back |
| Dense, five rows, ordinary B | 20 | 19 | 0.889 | Roll back |
| Q6_K, batch one | 16 | 14 | 0.813 | Roll back |
| Q6_K, batch two, common width range | 24 | 24 | 0.781 | Retain |
| Q6_K, batch two, extra native Metal BF16 widths | 2 | 2 | 0.680 | Retain |
| Q6_K, batch four, BF16 native Metal | 17 | 17 | 0.409 | Retain |
| Q6_K, batch four, BF16 MoltenVK | 10 | 10 | 0.787 | Retain |
| Q6_K, batch four, FP16 | 18 | 18 | 0.835 | Retain |

The rule required a median paired wall saving of at least 5% for each changed observation and a win in at least 10 of its 12 rounds. The ratio uses actual AUTO wall time against the old choice forced in the same round. Dense batch four at M=14, N=584, K=3200 improved 4.3% on Metal and 3.4% on MoltenVK. Five-row ordinary B at N=4728, K=4480 saved 4.2% on Metal. Q6_K batch one at M=16, N=3393, K=6400 tied on Metal and saved 3.4% on MoltenVK. The predeclared decision held back the entire affected families. This also leaves individually attractive shapes on their previous path.

The dense profile applies to aligned, packed independent matrices in the measured FP16 and BF16 input/output families. The product keeps the old estimates for FP32 inputs, batch four, ordinary B, and unmeasured layouts. The Q6_K product preserves the batch-one rule. At batch four its BF16 cutoff differs between native Metal and MoltenVK. An FP16 activation at 1025 columns can favor TILED even where a BF16 activation favors SKINNY. At batch two the extension starts at K=5632. Its release claim covers native Metal and MoltenVK on this 40-core device. The library identifies the M4 Max by adapter name, which can also match the 32-core configuration.

## Full-grid GPU gate

The GPU criterion uses median public AUTO time divided by the fastest eligible forced kernel's median GPU time, with a limit of 1.15 on every case. Each stage used 12 counterbalanced timing rounds, CPU references for the tested fixed-order paths, sampled dense matrix bounds where needed, and a byte comparison of AUTO against its selected algorithm. Inputs, outputs, layouts and epilogues match within each comparison. Computation follows the existing accuracy contracts. A different AUTO choice can change low bits because the two fixed-order algorithms sum differently. A forced algorithm pins its order and reproducible AUTO selects TILED.

Each table entry gives the **number above 1.15 / cases tested (worst regret)**. Discovery and recheck use the same shapes. Confirmation uses independent geometry. The composite column uses measured experimental AUTO where the final choice agrees and the measured previous forced implementation where the family was rolled back.

| Dataset and backend | Stock actual AUTO | Experimental actual AUTO | Final choices, composite |
|---|---:|---:|---:|
| Discovery / recheck, Metal dense | 8/23 (2.213) | 2/23 (1.181) | 4/23 (1.245) |
| Discovery / recheck, MoltenVK dense | 10/23 (1.841) | 1/23 (1.180) | 4/23 (1.271) |
| Discovery / recheck, Metal Q6_K | 25/34 (3.009) | 0/34 (1.069) | 3/34 (1.815) |
| Discovery / recheck, MoltenVK Q6_K | 17/34 (1.466) | 0/34 (1.082) | 3/34 (1.270) |
| Independent, Metal dense | — | 0/21 (1.131) | 3/21 (1.211) |
| Independent, MoltenVK dense | — | 0/21 (1.114) | 2/21 (1.162) |
| Independent, Metal Q6_K | — | 0/28 (1.149) | 3/28 (1.991) |
| Independent, MoltenVK Q6_K | — | 0/28 (1.126) | 2/28 (1.389) |

The experimental candidate passed all 98 independent GPU-gate cases. Three dense exceptions appeared when the discovery shapes were repeated. Metal reached 1.181 at 14 × 336 × 1536 transposed B in batch two and 1.165 at 5 × 3712 × 3840 ordinary B. MoltenVK reached 1.180 at 5 × 4096 × 4096 ordinary B. All three kept SMALL with SKINNY faster. The composite independent set above contains 44 qualified changes measured as AUTO, 32 unchanged choices measured as AUTO, and 22 previous choices measured as forced. Per-case forced-only regret and the source of every composite timing are in [final-projection.csv](results/final-projection.csv).

## Measured public selector after the rollbacks

The final verification checkout was `a3a1e28`. Its production primitives have identical content to `faac171`. The two backends reran all 98 independent shapes through the public AUTO entry points, using the same immutable inventories. All 98 actual selections agreed with the family decision table. This is a repeat on the frozen confirmation shapes after applying the predeclared rollbacks.

| Backend and operation | Actual over 1.15 | Actual max regret | Model max regret |
|---|---:|---:|---:|
| Metal dense | 1/21 | 1.195 | 1.211 |
| Metal Q6_K | 3/28 | 1.986 | 1.991 |
| MoltenVK dense | 2/21 | 1.170 | 1.162 |
| MoltenVK Q6_K | 2/28 | 1.398 | 1.389 |

For each retained family, the following compares the final AUTO wall time with the previous production choice forced in the same round. Cases at which the policy already chose the same algorithm are excluded from this change-only table.

| Qualified family | Changed observations | Cleared the paired wall gate | Median new / old wall | Largest new / old wall | Fewest rounds won |
|---|---:|---:|---:|---:|---:|
| Dense, transposed B, batch two | 12 | 12 | 0.543 | 0.720 | 12/12 |
| Q6_K, batch two, common widths | 12 | 12 | 0.824 | 0.903 | 12/12 |
| Q6_K, batch four, BF16 native Metal | 7 | 7 | 0.407 | 0.803 | 12/12 |
| Q6_K, batch four, BF16 MoltenVK | 4 | 4 | 0.802 | 0.839 | 12/12 |
| Q6_K, batch four, FP16 | 8 | 8 | 0.859 | 0.924 | 12/12 |
| Q6_K, batch two, additional Metal BF16 width | 1 | 1 | 0.655 | 0.655 | 12/12 |

Metal recorded 4 GPU-gate misses. Its largest was 1.986× at M=14, N=3239, K=6144, batch 1, BF16 → FP32. Actual AUTO picked TILED and the fastest eligible forced kernel was SKINNY.

MoltenVK recorded 4 GPU-gate misses. Its largest was 1.398× at M=14, N=3239, K=6144, batch 1, BF16 → FP32. Actual AUTO picked TILED and the fastest eligible forced kernel was SKINNY.

All eight final GPU-gate misses occurred in families that the wall-time rule rolled back. The earlier composite used the previous forced choice for those cases. The direct repeat measured actual AUTO on each and left the full-grid release gate open.

The archive contains each case, 12 paired raw rounds for every arm, numerical checks, environment receipts and JUnit XML. The standalone scorer matches every final choice against its frozen prediction. [Final AUTO observations and their frozen predictions](results/product-vs-projection.csv) · [Decision protocol](README.md) · [Evidence hashes](results/SHA256SUMS)

The compact copy includes decisions, case tables and receipts. Its results manifest covers those files; the complete XML and raw observations are on the local selector-review branch and in the raw archive.
