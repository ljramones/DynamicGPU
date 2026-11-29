# Step 13 selector checkpoint

The 40-core M4 Max completed stock discovery on all 206 configurations. Each actual AUTO / forced implementation comparison uses 12 counterbalanced hardware rounds. The first candidate is frozen in 37fcc92. The first frozen candidate has since completed its public confirmation. The historical holdout passed 98/98, all 44 retained choices still qualified, and all eight former misses switched to SKINNY and won all 12 paired rounds. The independent holdout contained six remaining GPU misses, and two broader dense families failed their paired shipping metric. A second candidate was sealed in c5e5754 before the final reserve.

| Stock discovery | Product/backend cases | AUTO GPU misses over 1.15 | Maximum regret |
|---|---:|---:|---:|
| Metal dense | 37 | 5 | 1.904 |
| Metal Q6_K | 66 | 42 | 2.038 |
| MoltenVK dense | 37 | 14 | 1.764 |
| MoltenVK Q6_K | 66 | 39 | 1.424 |

Applying the frozen Java cost functions to the historical inputs preserves all 44 previously qualified implementation choices. The following reconstruction uses Step 12 timings from forced stock kernels to test each proposed selection. These are projections; the public timing remains the decision metric.

| Backend | Family | M × N × K | Input → output | Step 12 AUTO / best GPU | Proposed forced / former forced wall | Paired wins |
|---|---|---|---|---:|---:|---:|
| metal | dense | 15 × 488 × 3328 | FP16 → FP32 | 1.195 | 0.838 | 12/12 |
| metal | q6k | 16 × 3393 × 6400 | BF16 → FP32 | 1.581 | 0.635 | 12/12 |
| metal | q6k | 14 × 3239 × 6144 | FP16 → FP16 | 1.273 | 0.786 | 12/12 |
| metal | q6k | 14 × 3239 × 6144 | BF16 → FP32 | 1.986 | 0.506 | 12/12 |
| vulkan | dense | 5 × 4216 × 3968 | FP16 → FP32 | 1.170 | 0.858 | 12/12 |
| vulkan | dense | 5 × 4408 × 4224 | FP16 → FP32 | 1.170 | 0.858 | 12/12 |
| vulkan | q6k | 14 × 3239 × 6144 | FP16 → FP16 | 1.266 | 0.794 | 12/12 |
| vulkan | q6k | 14 × 3239 × 6144 | BF16 → FP32 | 1.398 | 0.720 | 12/12 |

On the discovery panel, all 150 proposed route changes select the fastest forced kernel in their stock rounds. The median projected caller saving for those products is 136.4 µs. This in-sample estimate does not establish the held-out benefit.

All eight original misses project to SKINNY, which was fastest in the original timings. The proposed MoltenVK ordinary-B cost leaves another miss at M=5, N=3896, K=3584 in the new discovery (1.214×); the new cost still ranks SMALL first. The final qualification and product commits are recorded separately after the second hardware batch.
