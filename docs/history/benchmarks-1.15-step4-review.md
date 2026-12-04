# DynamisGPU 1.15 Step 4 independent review

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamicGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

Reviewed `perf/1.15` at `078ebed` on 2026-11-26. This handoff uses the committed M4 Max timings and the source that produced them. The Step 4 report records successful portable, native Metal, MoltenVK and lavapipe validation. This review recalculated the figures from the archived CSVs. [Step 4 report][report] · [Previous recommendations][prior]

**Decision.** Accept the Metal row-edge kernel and the dense GEMM selector refit. Document the measured scope of bitwise parity and the selector’s worst observed GPU time before release. Keep FP16 reconstruction an explicit precision choice. Spend the next benchmark run on the short prompts and projection sizes that determine whether a Java caller should use the direct path. Another Metal tile variant can wait for that evidence.

## 1. The row-edge kernel works, including at the held-out boundaries

The previous matrix kernel staged both operands through threadgroup memory when a row tile crossed M. The new kernel loads eight valid A rows starting at the earlier of the intended row and `m−8`, then maps the valid results back to their logical rows. It specializes this path separately so interior tiles keep their previous loop. It applies to an untransposed A, at least eight rows, a complete column tile and K divisible by eight. This explains why it can accelerate a 127-row projection while a 128-row projection already runs at full-tile speed. [Metal kernel][kernel]

The table uses the same metric across both A/B files. Each entry is the **new GPU median divided by the old GPU median**, across three projection shapes and both B layouts. Lower is faster.

| M | New / old GPU time | Interpretation |
|---|---:|---|
| 32 | 0.354–0.549 | One partial row tile |
| 127 | 0.434–0.633 | One full tile row and 63 useful rows in the last |
| 129 | 0.637–0.885 | Two full tile rows and one useful row in the last |
| 191 | 0.480–0.721 | Two full tile rows and 63 useful rows in the last |
| 193 | 0.589–0.931 | Three full tile rows and one useful row in the last |
| 64, 128, 192, 512 | 0.991–1.005 | Full tile rows |

**Suggested release figure:** partial-row products took **0.35–0.93×** the previous kernel’s GPU time across all measured shapes. The original 0.35–0.72× range omits the one-row tails at 129 and 193. At the tested full-height shapes, timings were within about 1% of the baseline. Compiling both sources side by side also identified a discarded version that slowed full tiles by 19–29%. Keep that A/B harness for future matrix-kernel work. [Main A/B][ab] · [Held-out A/B][held]

**Precision wording matters for existing callers.** The forced old/new matrix A/B compared every FP32 output bit on its FP16-input projection grid. The separate row-edge conformance test compared the new kernel with physically padded rows across 960 cases, including FP16/FP32 inputs and outputs, epilogues, batch two, output padding and guards. Those are different comparisons. Six of the 156 dense shapes changed their ordinary AUTO route between Steps 3 and 4. Five now use matrix hardware, including `m=32, n=k=4096` in both B layouts. One switches from SMALL to SKINNY. A change in summation order can change output bits while satisfying the selected algorithm’s existing bound. Mention this explicitly in release notes and point callers requiring stable reference bits to reproducible TILED for the supported exact cases. [Conformance test][conformance] · [GEMM contracts][gemm] · [Step 3 selector][oldsel] · [Step 4 selector][sel]

One small coverage correction belongs in the Step 4 report. The new 960-case test uses N values 64, 192 and 128, all multiples of 64. It does cover ragged K at 100. Other reference tests include ragged N. A focused padded comparison such as `m=65, n=129, k=72` would exercise fast full-column tiles and the final staged column tile in one launch. [Conformance test][conformance]

## 2. The selector passes. Its all-observation maximum is 1.105×

For each backend, section, shape, batch, layout and input precision, compute `AUTO GPU median / minimum forced GPU median` within that same section. There are 164 independently timed cases on Metal and 156 unique shapes. Some shapes appear in both the sweep and the decode grid.

| Metal selector metric | Result |
|---|---:|
| Step 3 worst, keeping all 164 timed cases | 1.07790× |
| Step 4 worst, keeping all 164 timed cases | **1.10524×** |
| Step 4 worst, retaining the last section for each of 156 unique shapes | 1.05397× |
| Step 4 cases above the 1.15× GPU gate | **0 of 164** |

The difference is reproducible from one shape. For `m=16, n=k=4096, Bᵀ`, AUTO chose SMALL in both sections. In the sweep it took 347.009 µs against 313.966 µs for forced SKINNY, or 1.105×. In the decode grid it took 309.262 µs against 298.929 µs, or 1.035×. Retaining the last section discards the first timing. Publish the gate as passed and compare Steps 3 and 4 with the same grouping rule. Add a seed-fixed, held-out group-boundary sweep before refitting again. The current MoltenVK performance estimate comes from applying the new model to Step 3 timings. A fresh alternating run would measure the current public selection directly. [Final selector CSV][sel] · [Earlier selector CSV][oldsel] · [Cost-model fixture][fixture]

GPU regret and Java latency also answer different questions. At `m=1, n=k=512, Bᵀ`, both routes selected SKINNY. AUTO and forced took 3.721 and 3.694 µs on GPU, respectively, and 6.881 and 5.404 µs wall. This is a candidate for profiling per-encode overhead if short products become material to the application trace. It gives no reason to change which kernel handles that shape. [Final selector CSV][sel]

## 3. What 654 tok/s means and what the resident control buys

| Metal, 32-layer Q4K synthetic prefill | Quantized TILED | Direct unpack + dense GEMM | Resident FP16 from identical Q4K bytes | Direct speedup over TILED |
|---|---:|---:|---:|---:|
| Step 4 final, 512 tokens | 286.1 tok/s | **654.1 tok/s** | 711.2 tok/s | **2.29×** |
| Step 4 final, 2,048 tokens | 219.6 tok/s | **572.2 tok/s** | 579.4 tok/s | **2.61×** |

Step 3 recorded 750.7 and 654.2 tok/s for those prompt lengths. An earlier Step 4 session recorded 550.2 and 625.0. Both 512 and 2,048 are full-height products. The independent kernel A/B found essentially equal full-tile performance at the sizes it measured. There is no paired old/new whole-stack comparison demonstrating a regression or a gain at these two prompt lengths. For an application-level claim about the new edge kernel, time short or odd-length prompts with each kernel in the same session. For a typical-throughput claim, run the sustained Q4K workload. The fixture reuses one physical layer’s weights across 32 layers and excludes embedding, output head and sampling. [Final stack run][stackcsv] · [Earlier Step 4 run][earlier] · [Step 3 stack run][step3block] · [Fixture description][phase]

The fourth arm is a strong control. It reconstructs resident FP16 from the **same packed bytes** before timing and uses the same dense GEMM, epilogues and activations as direct. Direct’s final wall median exceeded resident by 62.9 ms at 512 and 44.4 ms at 2,048. The earlier run found 78.7 and roughly 96 ms. Expressed against resident time these are **8.7–9.2% at 512 and 1.3–3.0% at 2,048**. They estimate the benefit of moving unpack outside the pass with the current GEMM and memory-access patterns. A fused kernel could change weight traffic, tiling or occupancy and could beat or fall short of this comparison. A hard 9% ceiling on fusion does not follow. [Stack implementation][stack] · [Final run][stackcsv] · [Earlier run][earlier]

The CSV retains per-arm medians and GPU percentiles. At 2,048 tokens, the final 44 ms wall difference is small beside either arm’s roughly 0.5–0.7 s GPU p10–p90 span. Correlated drift could cancel in paired differences. Recover that information in the next run by saving each round’s wall/GPU/encode times and order. Counterbalance which path precedes each other path, or run a smaller direct/resident comparison alternating AB and BA. Report the median and spread of the **within-round wall differences**. The current archives cannot identify the thermal contribution by themselves. [Timing loop][stack] · [Final run][stackcsv]

## 4. Next decision for public quantized prefill

The Step 4 Metal single-product gate measures FP16 activations, FP32 C, transposed B and preallocated scratch. The direct route beats quantized TILED on all three measured Q4K projections at M=17. At that same M, 4096² Q4 takes **1.053×** TILED’s wall time and remains slower at M=32. At M=127 the former long-K Q4K problem is resolved. Direct now takes about **0.57×** TILED’s wall time there. These results justify a targeted routing experiment. A universal cutoff of 17 would already make a measured case slower. [Prefill gate][gate] · [Probe implementation][probe]

1. **Fill the decisions the current grid cannot make.** Add `n=1024, k=4096`. Each of the model’s 32 layers has **two** GQA projections of that size, K and V. Include Q4M/32, Q4M/128 and Q5K. Run deciding shapes with FP16 C and the stack’s actual epilogues. Check output projection/down with residual and gate with SiLU and its gate operand. Concentrate around 16/17, 32, 63/64/65 and 127/128/129. If considering going below 17, compare against the fastest eligible SKINNY or TILED path as well. Q6K already changes to TILED from M=14. [Stack projections][stack] · [Gate][probe] · [Quantized selector][qgemm]
2. **Demonstrate the caller benefit.** Time an odd or short whole-stack pass at representative lengths such as 17, 63, 65 and 127. Save selected algorithms per projection, whole-pass wall time, per-round spread and a correctness check. Compare existing quantized AUTO, the permitted direct path and the proposed routing choice. An old/new forced-matrix comparison on the same short stack isolates the effect of this specific kernel change. Measure crossover on MoltenVK independently. Keep its rule specific to the measured device and format.
3. **Keep the precision decision independent of the speed decision.** Preserve the default quantized API. Inside an explicit FP16-reconstruction mode, require eligible FP16 activations, range-checked packed weights and reusable scratch with a working fallback. Exercise the public Java entry with the rounded-weight CPU reference, the full epilogue and the applicable accuracy bound. A maximum scratch allocation on these shapes is 112 MiB. The previous review details range, lifetime and reproducibility requirements. [Step 3 API recommendations][prior]
4. **Then take the trace that serves NNJava.** The 20-minute Q4K duty cycle can establish typical throughput once raw timings and thermal/pool telemetry are available. The paired 4K/32K decode trace still addresses a separate per-token cost. Prioritize another edge variant or fused dequantizing kernel only if the workload measurements put that cost back on the critical path.

[report]: benchmarks-1.15-step4.md
[prior]: benchmarks-1.15-step3-review.md
[phase]: ../benchmarks-1.15-phase0.md
[ab]: https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step4/kernel-ab-final.csv
[held]: https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step4/kernel-ab-heldout.csv
[sel]: https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step4/selector-final.csv
[oldsel]: https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step3/selector-alternating.csv
[gate]: https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step4/prefill-gate.csv
[stackcsv]: https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step4/block-compare.csv
[earlier]: https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step4/block-compare-earlier-run.csv
[step3block]: https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step3/block-compare.csv
[stack]: ../../dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/TransformerBlockConformance.java
[probe]: ../../dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/PerfProbeConformance.java
[conformance]: ../../dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/GemmF16Conformance.java
[fixture]: ../../dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/GemmF16Test.java
[qgemm]: ../../dynamis-gpu-primitives/src/main/java/org/dynamisengine/gpu/primitives/QuantizedGemm.java
[gemm]: ../../dynamis-gpu-primitives/src/main/java/org/dynamisengine/gpu/primitives/GemmF16.java
[kernel]: ../../dynamis-gpu-primitives/src/main/resources/org/dynamisengine/gpu/primitives/metal/gemm_f16_simdgroup.metal
