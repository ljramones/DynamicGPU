# Step 20 · 4K decode under two schedules

On the M4 Max, Llama 3.1 8B Instruct Q4_K_M ran through NNJava’s Step 19 release-candidate API package and the pinned llama.cpp engine. Each value pools eight complete 128-token responses after an identical warm response in the same resident engine. The results separate prefix construction from decode. All 1,548 captured vectors reproduced the respective engines’ frozen Step 19 output, with 128,256 FP32 logits per vector.

| Schedule | Occupied depth | NNJava tok/s | llama.cpp tok/s | NNJava share | Gap ms/token | ms/token to 90% |
|---|---|---|---|---|---|---|
| only | 4096 | 57.85 | 69.40 | 83.4% | 2.877 | 1.276 |
| mixed | 4096 | 52.24 | 59.61 | 87.6% | 2.368 | 0.504 |
| mixed | 32768 | 31.16 | 34.69 | 89.8% | 3.272 | 0.069 |

The short-only periods opened two 4K engines. The mixed periods opened the two additional 32K engines and interleaved all four arms. Each column below shows the change in milliseconds per token at 4K when the 32K workload was introduced. A positive number means the mixed schedule took longer.

| Fresh period set | NNJava change | llama.cpp change | Change in NNJava–llama.cpp gap |
|---|---|---|---|
| Pooled | 1.855 | 2.365 | -0.509 |
| 1 | 1.958 | 3.457 | -1.499 |
| 2 | 1.753 | 1.272 | 0.481 |

The gap narrowed in one paired set and widened in the other. The crossover measures sensitivity to schedule. GPU clocks, memory residency and handoff are possible mechanisms requiring separate measurement.

Thermal readings by period (0 nominal, 1 fair) were 1: 0 x 8, 2: 1 x 8, 3: 1 x 8, 4: 1 x 8. All 32 power observations showed AC and no swap was in use.

## Sparse 4K hardware timing

| Engine | Mean adjacent control ms/token | Trace / control ratios | Bracket gate |
|---|---|---|---|
| nnjava | 16.693 | 1.024 / 1.000 | Pass |
| llama | 13.607 | 1.027 / 1.029 | Pass |

| Work compared | NNJava ms/token | llama.cpp ms/token | NNJava minus native | Coverage, NNJava / native | Attribution | Included work |
|---|---|---|---|---|---|---|
| Q/K/V projections | 2.099 | 1.730 | 0.369 | 100.0% / 100.0% | Pass | same weighted products |
| Up, gate and activation | 4.594 | 4.994 | -0.400 | 100.0% / 100.0% | Pass | same projections and SwiGLU |
| Attention | 3.024 | 1.759 | 1.265 | 100.0% / 100.0% | Pass | main and combine across layers |
| Vocabulary projection | 1.008 | 0.949 | 0.059 | 100.0% / 100.0% | Pass | full vocabulary head |
| FFN down | 2.975 | 3.115 | -0.140 | 100.0% / 100.0% | Pass | NNJava includes residual addition |
| Attention output | 1.115 | 0.883 | 0.231 | 100.0% / 100.0% | Pass | NNJava includes residual addition |

Each profile used two 128-call counter traces with independently verified clock intervals and full-logit checks. Java sampled one rotating complete layer and the two final dispatches in each call. The native trace joined its weight bindings to the actual matrix and accounted for every included dispatch stratum. The two roles including residual additions have different kernel boundaries. The native miscellaneous group spans operations reported separately by NNJava. These estimates apply inside the successful diagnostic runs and do not sum to a wall-time decomposition.

A hypothetical 10% reduction in this attention estimate would save 0.302 ms/token if all of it reached the caller. The 4K-only run needed 1.276 ms/token to reach 90% of its native control. The mixed run needed 0.504 ms/token.

| Attention stage | NNJava ms/token | llama.cpp ms/token | Difference ms/token |
|---|---|---|---|
| Main dispatch | 2.691 | 1.619 | 1.073 |
| Combine | 0.333 | 0.141 | 0.192 |

Among the aligned mathematical groups, Attention showed the largest positive NNJava excess at 1.265 ms/token.

### Other native dispatches

| Native Metal function | Dispatches per token | Estimated ms/token | Sampled / observed strata |
|---|---|---|---|
| kernel_bin_fuse_f32_f32_f32_4 | 64.0 | 0.246 | 1/1 |
| kernel_get_rows_f32 | 2.0 | 0.009 | 1/1 |
| kernel_rms_norm_mul_f32_4 | 65.0 | 0.427 | 65/65 |
| kernel_rope_norm_f32 | 64.0 | 0.304 | 2/2 |
| kernel_set_rows_f32_i64_f16 | 64.0 | 0.318 | 1/1 |

These function names and counts are from the observed native inventory. They retain the native kernel boundaries. NNJava fuses residual additions into its output and down products, so either product in isolation omits that native work.

The raw trajectory and token tables retain response order and call offsets. The paired-period table also retains first-call, calls 2–64 and 65–128 effects. The periods use the original Step 19 fixture and establish the result for that checkpoint, continuation and machine.
