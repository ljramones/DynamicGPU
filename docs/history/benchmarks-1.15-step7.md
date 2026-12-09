# DynamisGPU 1.15 Step 7 measurements on the M4 Max

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

The production candidate for this run is `44e554c` on `perf/1.15`. All routing alternatives, diagnostic instrumentation and the comparison shader in this experiment live in the benchmark harness or its evidence. The benchmarks ran from an isolated worktree. The delivered Git bundle captures the benchmark harness in commit `09537ff`. Hardware work ran serially on AC. The public precision and reproducibility policies are those of the candidate. [Frozen test cases](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/grids/FREEZE.md) · [Environment and unpack precision checks](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/environment.json)

## Short-prompt routing

We measured a synthetic Llama-3-8B-shaped stack with 32 logical layers sharing one physical layer’s weights, 12 paired whole-Java-call rounds and a fresh seed (7331) for weights and activations. The 33-token experiment held the other five projections fixed separately on the public exact-weight route and on direct FP16 reconstruction. At each precision setting the three alternatives were the existing K/V route, two 16-row matrices plus a one-row tail, and one dispatch with three 11-row matrices sharing packed Q4K weights. The 15/16-token MoltenVK experiment repeated the Step 5 mixed route with K/V on SKINNY. The other five projections reconstructed FP16 weights. Each comparison used the predeclared 5% median paired wall-time margin and a minimum of 10 wins in 12 rounds. [All paired decisions and seven actual routes](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/results/stack.csv)

| Whole stack | Public or direct control, ms | Challenger, ms | Median paired wall ratio | Wins |
|---|---:|---:|---:|---:|
| Metal, 33 tokens, exact-weight background, K/V three by eleven | 244.77 | 230.93 | 0.944 | 12/12 |
| MoltenVK, same | 401.31 | 368.66 | 0.919 | 12/12 |
| Metal, 33 tokens, direct background, K/V three by eleven | 192.44 | 188.61 | 0.982 | 12/12 |
| MoltenVK, same | 322.57 | 323.04 | 1.001 | 4/12 |
| MoltenVK, 15 tokens, five direct projections | 247.23 | 215.62 | 0.877 | 12/12 |
| MoltenVK, 16 tokens, five direct projections | 262.63 | 209.76 | 0.799 | 12/12 |

**Decision.** At 33 tokens, use the three-by-eleven plan as the candidate for the exact-weight Q4K K/V route on this device. Keep direct K/V when the caller already permits FP16 reconstruction. The smaller Metal improvement on that background falls inside the decision margin. At 15 and 16 tokens, the MoltenVK mixed route clears the threshold on a second seed, with the same direction as Step 5. On the exact-weight background the incremental wall-time gains of three-by-eleven over the earlier split were 1.35% on Metal and 2.28% on MoltenVK. The 5% gate is met against public AUTO. Both split variants produced bit-identical final 32-layer outputs on each backend for each background. Switching from public TILED to SKINNY can change summation order. A production caller must retain the documented algorithm contract and the ability to force reproducible TILED. The largest sampled layer-zero error-to-bound ratio across these stack runs was 0.185. Full-stack checks covered output finiteness and split/even parity on identical routes for the other projections.

For the measured compact K/V layout, the caller can encode the winning 33-row product using the existing forced quantized SKINNY implementation, with a single matrix of packed weights. Use this shape for that call.

```java
var shape = GemmF16.Shape.ofTransposedB(11, 1024, 4096, 1f, 0f)
        .withBatch(3, 11L * 4096, 0, 11L * 1024);
```

## Selector validation

The dense candidate was frozen at the existing production commit before this test. Of 40 cases per backend, 35 use geometries absent from Step 6, four revisit the old seam with new input types and one repeats the prior ordinary-B miss. The grid includes short/long K, odd M, batches 2–4, BF16/FP32 inputs and FP16-C residual cases. AUTO and supported forced kernels ran in 12 rounds. FP32 SIMD-group matrix is an explicit-only option and is excluded from the selector gate. The previous policy is scored by timing its forced choice on the same rounds. [Frozen dense grid](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/grids/dense.csv)

| Backend | Previous estimator misses / 40 | Candidate misses / 40 | Worst candidate | Candidate p95 | Changed choices over 1.15 / changed |
|---|---:|---:|---:|---:|---:|
| Metal | 16 | 2 | 1.615 | 1.134 | 0 / 14 |
| MoltenVK | 11 | 3 | 1.422 | 1.172 | 0 / 14 |

**Decision.** Retain the C1 refit for its measured single-product benefit. The universal 1.15× gate remains open. The largest new miss on both backends is the same transposed-B batch of two (M=11, N=544, K=2048). Both estimators choose SMALL where SKINNY is faster. Metal also misses on M=15, N=496, K=3584, batch four. MoltenVK misses on two ordinary-B cases at M=5, K=4096, N=4288 and 4352. The latter was the prior 1.168× miss and now measures 1.247×. Every changed choice passed on both backends. Among those 14 choices, the worst regret was 1.009× on Metal and 1.018× on MoltenVK. All measured BF16 and FP32 input cases passed their selector gates. These observations support the measured types and shapes and identify two further calibration regions. [Metal cases](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/results/metal-sealed/cases.csv) · [MoltenVK cases](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/results/vulkan-sealed/cases.csv)

## Q6K selection through the public API


The Q6K/256 holdout timed the **actual patched public AUTO**, forced SKINNY and forced TILED on the same packed weights, with rotation beyond 256 MiB per case. Every public result matched the selected forced kernel across the full output. Separate CPU checks covered every column in the first, middle and last rows of each batch with the algorithm’s own summation order. The win criterion was a ≥5% median paired wall-time advantage and at least 10/12 wins. All 38 decisions matched across Metal and MoltenVK.

| Public Q6K policy, per backend | Outcomes |
|---|---|
| N ≤ 1024, 16 observed cases | AUTO selected SKINNY and it won in all 16, including the measured longer K, BF16 input and batch-two cases. |
| N > 1024, 22 cases | Forced SKINNY decisively beat public TILED in 19. At 4096², TILED won for M=15 and 16 and M=14 was inconclusive. |
| Worst public / fastest GPU time | Metal 4.626× at N=1025, M=16, K=4096, BF16→FP32. MoltenVK 3.569× at N=1025, M=14, K=8192, FP16. |

**Decision.** Retain the existing Q6K patch. The general release rule still misses a broad region immediately above N=1024. For K=4096, batch one, M=14–16, SKINNY won even at N=3072. Its paired wall time there was 0.758–0.870× TILED on Metal and 0.764–0.879× on MoltenVK. At N=1024/M=16 on Metal the ratio rose from about 0.40 at batch one to 0.84 at batch two, showing that batch size affects the crossover. The data justify using SKINNY at the measured winning points and evaluating a wider shape-aware rule on independently sealed cases before changing the generic cutoff. [Metal Q6K cases](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/results/metal-qboundary/cases.csv) · [MoltenVK Q6K cases](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/results/vulkan-qboundary/cases.csv)

## 4K decode attribution

Each sample includes an 8,192-byte input upload, the same 32 layers and one awaited Metal submission at a fixed occupied 4K context. Twelve paired ordinary/profiled tokens ran before the ten-minute workload and twelve after it, with alternating order. The diagnostic bridge exposed calibrated start/end intervals from the same counters as the public per-dispatch durations. The analysis unions the intervals within each individual command buffer before taking medians. The load and trace windows use separate timers.

| Window | Ordinary GPU / wall, ms | Profiled GPU / wall, ms | Compute interval union, ms | Profiled GPU outside union, ms | Profiling cost, paired GPU / wall |
|---|---:|---:|---:|---:|---:|
| Before load | 16.106 / 19.440 | 18.345 / 22.621 | 15.573 | 2.788 | 13.0% / 16.8% |
| After-10Min load | 17.724 / 19.964 | 19.646 / 22.942 | 16.932 | 2.606 | 11.2% / 14.3% |

**Decision.** The profiled tokens had 2.60–2.78 ms between their measured compute intervals. Only about 0.004 ms separated the command-buffer total from the span between first and last compute timestamps. Enabling profiling gives each dispatch its own compute encoder and raised measured GPU time by 11–13%. Six gaps greater than 100 µs accounted for roughly 83% of the post-load interval gaps. The median of the 447 gaps in a profiled token was about 0.42 µs. The ordinary token’s corresponding inter-dispatch gap remains unmeasured. The earlier estimates of recoverable time, either 0.9 or 3 ms, cannot be used to forecast fusion or Java overhead. After the load, the profiled token attributed 12.804 ms to the 224 projections and 2.353 ms to attention decode. The ordinary token’s paired wall-minus-GPU median was 2.198 ms. Each figure has its own timing scope. [Matched token measurements](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/results/profile/token-windows.csv) · [Per-stage times](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/results/profile/token-stages.csv)

## The down projection

Both products now compute M=1, N=4096, K=14336, with the same activation, FP16 output, residual addition and weight rotation beyond cache. The dense control uses the reconstructed weights individually rounded to FP16. It reads about 3.56× the weight bytes of Q4K to compute the same 4,096 outputs. Every output was checked against its own CPU reference. On Metal a third arm changed the last fixed-order reduction from threadgroup storage and barriers to 32-lane SIMD shuffles, with identical Q4K input, output and summation tree.

| Backend and kernel, actual down shape | Median GPU, µs | Median wall, µs | Paired wall ratio vs production Q4K |
|---|---:|---:|---:|
| Metal, FP16 dense | 287.24 | 289.66 | 2.809 |
| Metal, Q4K group | 100.31 | 103.46 | 1.000 |
| Metal, Q4K shuffle | 100.77 | 102.89 | 0.987 |
| MoltenVK, FP16 dense | 294.60 | 299.75 | 2.312 |
| MoltenVK, Q4K group | 124.74 | 129.94 | 1.000 |

**Decision.** Keep the production Q4K reduction on the down projection. Its Metal shuffle variant saved 1.3% in paired wall time and won 8/12 rounds, below the 5% and 10/12 requirement. On a separate 4096² control the shuffle did meet the wall-time margin (5.7%, 12/12). That single shape/seed is a separate lead. At constant weight count, the long-K down shape was the fastest of the three Metal Q4K geometries (100, 125, 129 µs at K=14336, 8192, 4096 respectively). Changing K also changes output width and parallelism. The evidence rules out the tested barrier replacement as the large down-projection improvement anticipated from Step 6. A different split-K or fused-dispatch design would require its own measurement. [All matched projections](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/results/profile/down-projections.csv) · [Diagnostic bridge and shader](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/instrumentation/README.md)

## Verification and scope

The 12 timed stages comprised five stack comparisons, four frozen grids, one Metal token trace, and two projection probes. The two precision checks ran first on the unchanged production revision. All numbers in the stack and trace sections come from the synthetic stack with separate per-layer KV state, fixed positions and shared physical layer weights. They do not establish a new NNJava or llama.cpp rate. The trace conditioning completed 370 cycles in ten minutes (189,440 prefill and 11,840 decode tokens). All 12,210 observations reconciled with the cycle counters.

The 33-row candidate is implementable using the existing batching API. The direct path in this study is a harness composition with FP16 activations, caller-permitted FP16-rounded weights and reusable scratch. A future public API needs range eligibility checked against the actual weight version, in-flight scratch ownership, fallback behavior and a reproducible mode. BF16 activations would require an independently qualified conversion or mixed-operand GEMM. The real-model milestone remains matched teacher-forced logits and then throughput on the same checkpoint, token IDs and context.

### Final conformance

| Suite | Tests reported | Skipped | Failures / errors |
|---|---:|---:|---:|
| Portable | 575 | 283 | 0 / 0 |
| Native Metal | 575 | 166 | 0 / 0 |
| MoltenVK | 575 | 163 | 0 / 0 |
| Cross-backend | 4 | 0 | 0 / 0 |
| Mesa lavapipe (reported Vulkan suites) | 186 | 19 | 0 / 0 |

The serial queue ran from 14:50:23 to 15:19:01 UTC on November 27, 2026. All 17 attempts passed execution and accuracy validation. Performance gate misses are reported by case above. The run manifest checks non-overlap and records fresh XML and command lines. Conformance counts are deduplicated by reported class, including the lavapipe Vulkan classes printed by the container script. The initial restricted-host Metal preflight had no adapter available to its JVM. The timed queue ran with confirmed native hardware access. [Run ledger](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/raw/manifest.jsonl) · [Raw records, commands and analysis](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step7/README.md)
