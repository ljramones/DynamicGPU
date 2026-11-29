# Step 13 selector qualification on the 40-core M4 Max

The final public selector cleared 678 of 718 product/backend observations across five grids. The previous Step 12 release grid contributes 98 observations and eight known misses. The remaining grids test neighboring shapes and held-out geometries, including two independently frozen panels. The 1.15× gate uses AUTO median GPU time divided by the fastest eligible forced median. The library branch contains the separately committed Q6_K and dense selectors that qualified for retention. See the final family notes below for any exception.

| Grid | Observations | Stock misses | Final misses | Worst final public GPU regret | Changed vs stock | Changes meeting paired gate |
|---|---:|---:|---:|---:|---:|---:|
| Step 12 historical | 98 | 8 | 3 | 1.188 | 13 | 13 |
| Initial discovery repeat | 206 | 100 | 12 | 1.233 | 128 | 128 |
| First independent holdout | 166 | 91 | 12 | 1.373 | 106 | 106 |
| Supplementary calibration repeat | 114 | 55 | 4 | 1.303 | 63 | 63 |
| Second sealed holdout | 134 | 63 | 9 | 1.374 | 68 | 68 |

## Eight original misses

All times are warm microseconds per product. The table compares the previous public choice forced in the final process against actual AUTO, rotating within twelve rounds. The wall ratio is the median of paired ratios. The stock regret comes from the original Step 12 hardware archive.

| API | Family | M × N × K | Input → output | Old → final | Step 12 regret | Final regret | Old wall µs | Final wall µs | Paired wall ratio | Wins |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Metal | dense | 15 × 488 × 3328 | FP16 → FP32 | SMALL → SKINNY | 1.195 | 0.999 | 168.1 | 143.8 | 0.855 | 12/12 |
| Metal | q6k | 16 × 3393 × 6400 | BF16 → FP32 | TILED → SKINNY | 1.581 | 0.994 | 1296.1 | 822.0 | 0.634 | 12/12 |
| Metal | q6k | 14 × 3239 × 6144 | FP16 → FP16 | TILED → SKINNY | 1.273 | 0.992 | 752.6 | 593.2 | 0.789 | 12/12 |
| Metal | q6k | 14 × 3239 × 6144 | BF16 → FP32 | TILED → SKINNY | 1.986 | 1.003 | 1233.1 | 624.1 | 0.506 | 12/12 |
| MoltenVK | dense | 5 × 4216 × 3968 | FP16 → FP32 | SMALL → SKINNY | 1.170 | 1.003 | 350.4 | 307.4 | 0.877 | 12/12 |
| MoltenVK | dense | 5 × 4408 × 4224 | FP16 → FP32 | SMALL → SKINNY | 1.170 | 1.002 | 377.8 | 332.3 | 0.880 | 12/12 |
| MoltenVK | q6k | 14 × 3239 × 6144 | FP16 → FP16 | TILED → SKINNY | 1.266 | 1.002 | 911.9 | 725.8 | 0.795 | 12/12 |
| MoltenVK | q6k | 14 × 3239 × 6144 | BF16 → FP32 | TILED → SKINNY | 1.398 | 1.005 | 992.5 | 721.0 | 0.727 | 12/12 |

44/44 previously qualified picks remained identical. 44/44 requalified against the kernel they replaced before Step 12. The initial candidate passed the historical 98/98 GPU gate, repaired all eight, and requalified the full 44/44. On its independent 166-observation holdout it reduced 91 stock misses to six. The four MoltenVK four-product observations that improved wall time 4.0–4.5% failed the 5% shipping threshold. One five-row ordinary-B change on MoltenVK saved 1.9% on the discovery repeat. These five observations all won 12/12. The first candidate was preserved without changing its pass/fail verdict.

## Qualification by family

Second candidate c5e5754070c0 was frozen at 2026-11-29T09:56:37-05:00. Final benchmark revision 1dfdd8a7a532 and product-only revision d0b7e03964f1 use the same production selector files. Family rollback applied: True. The first and second freezes precede their respective independent stock and candidate runs.

| API and family | Changed observations | Passed paired gate | Median wall reduction | Median µs saved | Worst paired wall ratio | Minimum round wins |
|---|---:|---:|---:|---:|---:|---:|
| metal-five | 24 | 24 | 16.9% | 49.0 | 0.926 | 12/12 |
| metal-four | 42 | 42 | 11.8% | 21.5 | 0.947 | 12/12 |
| metal-q6k-BF16-14 | 42 | 42 | 45.4% | 581.0 | 0.660 | 12/12 |
| metal-q6k-BF16-15 | 17 | 17 | 42.1% | 520.6 | 0.692 | 12/12 |
| metal-q6k-BF16-16 | 36 | 36 | 38.8% | 510.2 | 0.723 | 12/12 |
| metal-q6k-FP16-14 | 33 | 33 | 16.6% | 126.6 | 0.924 | 12/12 |
| metal-q6k-FP16-15 | 13 | 13 | 11.5% | 89.6 | 0.939 | 12/12 |
| metal-q6k-FP16-16 | 10 | 10 | 9.8% | 74.2 | 0.912 | 12/12 |
| vulkan-five | 35 | 35 | 16.2% | 56.0 | 0.922 | 12/12 |
| vulkan-four | 14 | 14 | 22.4% | 37.7 | 0.906 | 12/12 |
| vulkan-q6k-BF16-14 | 42 | 42 | 23.2% | 239.4 | 0.875 | 12/12 |
| vulkan-q6k-BF16-15 | 14 | 14 | 18.8% | 183.8 | 0.848 | 12/12 |
| vulkan-q6k-FP16-14 | 33 | 33 | 17.8% | 164.8 | 0.914 | 12/12 |
| vulkan-q6k-FP16-15 | 13 | 13 | 13.1% | 112.8 | 0.912 | 12/12 |
| vulkan-q6k-FP16-16 | 10 | 10 | 9.6% | 87.4 | 0.917 | 12/12 |

Second candidates rolled back before the assembled run: vulkan-q6k-BF16-16. The row cutoffs remain monotone after a rollback.

## Remaining gate exceptions

40 observations exceeded 1.15×. 0 changed observations in the final run failed the 5%/ten-win paired gate. The complete machine-readable exceptions include every repetition and exact shape in gate-misses.csv and failed-changes.csv (when nonempty).

| Phase | API | Family | M × N × K | Input | AUTO → fastest forced | GPU regret |
|---|---|---|---|---|---|---:|
| reserve | vulkan | dense | 5 × 4080 × 3760 | FP16 | SMALL → SKINNY | 1.374 |
| holdout | metal | dense | 5 × 4608 × 4176 | FP16 | SMALL → SKINNY | 1.373 |
| reserve | vulkan | dense | 5 × 4200 × 3936 | FP16 | SMALL → SKINNY | 1.322 |
| reserve | metal | dense | 5 × 4512 × 4464 | FP16 | SMALL → SKINNY | 1.310 |
| reextra | metal | dense | 5 × 4568 × 4592 | FP16 | SMALL → SKINNY | 1.303 |
| reserve | metal | dense | 5 × 4592 × 4400 | FP16 | SMALL → SKINNY | 1.302 |
| reserve | vulkan | dense | 5 × 4152 × 3824 | FP16 | SMALL → SKINNY | 1.290 |
| reserve | metal | dense | 5 × 4080 × 3760 | FP16 | SMALL → SKINNY | 1.268 |
| reserve | metal | dense | 5 × 4152 × 3824 | FP16 | SMALL → SKINNY | 1.241 |
| holdout | vulkan | dense | 5 × 4064 × 3712 | FP16 | SMALL → SKINNY | 1.238 |
| recheck | vulkan | q6k | 16 × 3393 × 8192 | BF16 | TILED → SKINNY | 1.233 |
| recheck | vulkan | q6k | 16 × 3201 × 6144 | BF16 | TILED → SKINNY | 1.217 |
| recheck | vulkan | q6k | 16 × 3239 × 6144 | BF16 | TILED → SKINNY | 1.206 |
| recheck | vulkan | q6k | 16 × 3265 × 6144 | BF16 | TILED → SKINNY | 1.206 |
| recheck | vulkan | q6k | 16 × 3393 × 6144 | BF16 | TILED → SKINNY | 1.203 |
| recheck | vulkan | q6k | 16 × 3457 × 6144 | BF16 | TILED → SKINNY | 1.202 |
| reextra | vulkan | q6k | 16 × 3401 × 6144 | BF16 | TILED → SKINNY | 1.197 |
| recheck | vulkan | dense | 13 × 488 × 3328 | FP16 | SMALL → SKINNY | 1.196 |
| recheck | vulkan | q6k | 16 × 3520 × 6144 | BF16 | TILED → SKINNY | 1.194 |
| reextra | vulkan | q6k | 16 × 3485 × 6912 | BF16 | TILED → SKINNY | 1.189 |
| regression | vulkan | dense | 5 × 3896 × 3584 | FP16 | SMALL → SKINNY | 1.188 |
| recheck | vulkan | q6k | 16 × 3649 × 6144 | BF16 | TILED → SKINNY | 1.188 |
| recheck | vulkan | q6k | 16 × 3328 × 6144 | BF16 | TILED → SKINNY | 1.186 |
| reserve | vulkan | q6k | 16 × 3529 × 6912 | BF16 | TILED → SKINNY | 1.185 |
| holdout | vulkan | q6k | 16 × 3353 × 6912 | BF16 | TILED → SKINNY | 1.184 |
| holdout | vulkan | q6k | 16 × 3227 × 5888 | BF16 | TILED → SKINNY | 1.174 |
| holdout | vulkan | q6k | 16 × 3571 × 7680 | BF16 | TILED → SKINNY | 1.173 |
| holdout | vulkan | dense | 5 × 4376 × 4736 | FP16 | SMALL → SKINNY | 1.173 |
| regression | metal | dense | 5 × 4728 × 4480 | FP16 | SMALL → SKINNY | 1.172 |
| holdout | vulkan | q6k | 16 × 3383 × 6912 | BF16 | TILED → SKINNY | 1.171 |
| holdout | vulkan | dense | 15 × 496 × 3488 | FP16 | SMALL → SKINNY | 1.167 |
| reextra | vulkan | q6k | 16 × 3375 × 5888 | BF16 | TILED → SKINNY | 1.166 |
| reserve | vulkan | q6k | 16 × 3367 × 5888 | BF16 | TILED → SKINNY | 1.165 |
| recheck | vulkan | dense | 5 × 4024 × 3584 | FP16 | SMALL → SKINNY | 1.160 |
| holdout | vulkan | q6k | 16 × 3411 × 6656 | BF16 | TILED → SKINNY | 1.159 |
| holdout | metal | dense | 5 × 4064 × 3712 | FP16 | SMALL → SKINNY | 1.159 |
| holdout | vulkan | dense | 15 × 480 × 3424 | FP16 | SMALL → SKINNY | 1.157 |
| regression | vulkan | dense | 5 × 4120 × 2304 | FP16 | SMALL → SKINNY | 1.156 |
| holdout | vulkan | q6k | 16 × 3277 × 6656 | BF16 | TILED → SKINNY | 1.156 |
| recheck | metal | dense | 5 × 4600 × 4096 | FP16 | SMALL → SKINNY | 1.151 |

## Numerical and conformance checks

Q6_K full-row checks compared all output columns of the first, middle and last activation row with the CPU implementation of the selected reduction. Dense checks compared sample outputs and batch corners with the corresponding reference or published bound. Public AUTO matched the selected forced implementation. SKINNY uses a different fixed summation order within the existing bound; forced and reproducible paths remain available. The run measured native Metal and MoltenVK on this 40-core M4 Max. Other M4 Max configurations sharing the adapter name have separate performance uncertainty.

| Profile | Executed | Profile skips | Failures | Errors | Exit |
|---|---:|---:|---:|---:|---:|
| portable | 298 | 289 | 0 | 0 | 0 |
| metal | 418 | 169 | 0 | 0 | 0 |
| moltenvk | 421 | 166 | 0 | 0 | 0 |
| cross | 4 | 0 | 0 | 0 | 0 |
| lavapipe | 170 | 19 | 0 | 0 | 0 |

These are selector timings for individual products. The Step 13 model-level latency, logits and context measurements have their own evidence.
