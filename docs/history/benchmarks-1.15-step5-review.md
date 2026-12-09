# DynamisGPU 1.15 Step 5 independent review

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

Reviewed local `perf/1.15` at `f8fb938`, including the test harness at `358e851`, the serial-run evidence and the two subsequent web reviews. This is a review of existing measurements. [Step 5 report][report] · [Run manifest][manifest] · [Conformance results][tests]

## Recommendation for Larry and Claude Code

Keep the explicit FP16 unpack primitive and advance the design of a **caller-permitted** direct quantized GEMM. Correct the routing analysis, fix the dense selector’s measured 32-group error, and compare direct with row-batched quantized SKINNY before freezing short-prompt cutoffs. The matched NNJava model run can proceed independently as its prerequisites become available. Another thermal run answers a different question and need not delay these decisions.

## What Step 5 established

| Question | Finding | Appropriate use |
|---|---|---|
| Does routing help a whole stack? | On the 32-layer Q4K fixture at 17 tokens, routed wall time was 0.813× the current quantized path on Metal and 0.791× on MoltenVK, with 12 wins in 12 paired rounds on each. Metal reached 0.479× at 193 tokens. | Evidence for an opt-in path. Actual cutoffs depend on available quantized alternatives, device, projection shape and epilogue. |
| How much does on-demand unpack cost at long prompts? | At 2,048 tokens, direct reached about 98.0% of pre-expanded resident FP16 throughput on Metal and 98.6% on MoltenVK. | Long-prompt unpack has little remaining cost relative to the current dense engine on this fixture. |
| What did the Mac sustain? | Over 744 cycles, phase-active rates were 568.2 prefill and 44.96 decode tok/s. Minutes 5–17 pooled at 582.8/45.53, and minutes 19–20 at 520.5/42.31. | Publish the 20-minute, AC Automatic result with its late window. Steady-state performance over an hour remains open. |
| Which problem dominates decode? | On Metal at 4K, Q4K projections cost 11.885 ms and the attention-decode kernel 2.180 ms. At 32K the figures were 11.763 and 11.897 ms, respectively. Attention combine adds 0.316/0.535 ms. | Projection work matters at both lengths. Attention explains the sharp increase with context. |

The soak interleaves one 512-token prefill with 32 single-token decodes at a fixed 4K position. One physical layer’s weights serve all 32 layers, with separate KV state. The points above concern that synthetic stack. The allocator samples held at 886.2 MiB used. The early concurrent attempts and failed compile are documented separately from the valid serial runs. [Paired stack records][routed] · [Whole-stack observations][stackdata] · [Soak summary][soak] · [Stage timings][stages]

## Two selector decisions

**Dense GEMM.** At M=16, K=4096 and transposed B, N=496→512 takes the selector across 31→32 column groups. Applying the current source formula makes estimated SKINNY time jump from about **67 to 298 µs**. Actual forced SKINNY stays near **68 µs on Metal**. AUTO switches to SMALL at N=512/528 and takes about 114 µs. MoltenVK makes the same choice with a 1.56–1.59× penalty. Variation under load explains some repeat-to-repeat changes. It cannot account for a discontinuity this large in the formula itself. Fit on fresh neighboring widths, row counts and K values. Validate on the original 496/512/528 cases, the archived grid with all repeated sections preserved, and fresh held-outs in both warmed and thermally loaded conditions. Keep the 1.15× GPU gate. A short stable reference workload between comparison blocks can flag drift. [Cost formula][dense] · [Held-out timings][held]

**Quantized GEMM.** The routing analyzer selects the fastest current implementation by median wall time, then partly uses the wins and ratio against AUTO to assign the verdict. Use that same fastest comparator for both the paired median ratio and the win count. Reapplying the written rule to **1,038 discovery/bridge rows and 336 validation rows** moves seven discovery outcomes from inconclusive to keep, preserves every direct win, and changes zero validation verdicts. Six are Q6K K/V at M=14–16 on the two backends. Direct beat AUTO in all 12 rounds but lost to forced SKINNY in all 12 in those six cases. The seventh is MoltenVK Q4M/128 down with residual at M=14. Retain both comparisons in the CSV, regenerate the published verdicts, and add a regression case where AUTO loses to a forced alternative. Make the Q6K correction shape-specific. The earlier 4096² measurements supported switching to TILED at 14, while these K/V products are 1024×4096. [Analyzer][analyzer] · [Routing matrix][matrix] · [Validation matrix][validation] · [Earlier cutoff evidence][step2]

Preserve epilogue-specific evidence. For Metal Q6K Q/O at M=63 the direct/best ratio is 0.944 without an epilogue and 0.958 with residual. Only the former meets the 0.95 margin. On MoltenVK the evidence brackets the upper K/V crossover for Q4, Q6K and Q8 between 66 and 127 rows. Measure that boundary before extending a rule throughout the interval. [Routing matrix][matrix] · [Frozen decisions][frozen]

## A short-prompt experiment using today’s public API

The quantized SKINNY shader has a 16-row accumulator limit, and Java rejects a forced 17-row dispatch. The Metal Q4K K/V measurements are about 100 µs for SKINNY at 16, 371 µs for TILED at 17, and 224 µs for direct at 17. Above 16 the published baseline is the public implementation that callers receive. A linear extrapolation of the 16-row measurement supplies a hypothesis to test. [Quantized GEMM][qgemm] · [Shader][shader] · [Discovery observations][rawroute]

**At 32 contiguous rows, two independent 16-row products can already execute in one dispatch with shared weights.** For the stack's batch-one contiguous layout, force quantized SKINNY and use this shape:

```java
var shape = GemmF16.Shape.ofTransposedB(16, n, k, 1f, 0f)
        .withBatch(2, 16L * k, 0, 16L * n);
```

The zero B stride shares the packed matrix. The A and C strides are in elements and point each batch at the next 16 rows. The existing gate and residual operands use the same flattened index as C. The same approach gives two groups of 12 at M=24. At 17 and 31, measure 16+1 and 16+15 on aligned buffer slices in one command encoder and one submission. Include the tail dispatch and any required view/copy work in wall time. Verify every output against the SKINNY reference for exact epilogues, and use its documented bound for gated SiLU. A general API also needs correct row-bias offsets, strides, and caller batch semantics. [Shape and strides][dense] · [Quantized dispatch][qgemm] · [Epilogue addressing][epilogue]

Start with Q4K K/V and Q4/Q8 Q/O at M=17/24/31/32/33. Alternate today’s AUTO, direct, and batched or split SKINNY using identical weights and FP16-C epilogues. Check both warmed reuse and rotated weights, since split products can reread the packed matrix. Take a winning variant to the short 32-layer stack before changing the routing table. If batched SKINNY loses, the existing direct evidence still stands. If it wins, narrow the short-prompt cutoff and retain the long-prompt route. A production AUTO change from TILED to SKINNY can change output bits because their reference summation orders differ; document the selected contract and preserve reproducible TILED.

## Decode and sustained performance

**The warmed host gap.** Across 23,808 paired soak decodes at fixed 4K, the median wall-minus-GPU time is **2.09 ms**, with p10–p90 of **1.75–2.30 ms**. The separate 12-round traces measure 3.60 ms at 4K and 3.18 ms at 32K on Metal. They have different warm-up and operating conditions. Retain both with workload labels. Device-side sampling and recording replay can reduce per-token host work. Demonstrate the benefit with advancing positions, correct KV ordering, the previous sampled token feeding the next step, and EOS handling. The entire wall-minus-GPU interval is not guaranteed to be removable. [Raw soak][soakraw] · [Decode trace][trace]

**The useful bandwidth comparison.** The stack reads about 3.93 GB of logical packed projection weights per token. At 4K that corresponds to 330 GB/s over 11.885 ms. Moving from 4K to 32K adds **3.76 GB** of unique FP16 KV history, reaching **4.29 GB total**. The attention-decode kernel takes 9.717 ms longer. At the measured streaming rate of 507 GB/s, the idealized incremental KV read takes 7.41 ms; at the nominal 546 GB/s it takes 6.88 ms. Subtracting either from the kernel time does not measure available optimization savings. Arithmetic, synchronization, memory access patterns and cache hits all affect the comparison. The Metal profiles put projection work first for short-context decode and attention alongside it for long-context decode. MoltenVK’s incomplete dispatch timestamps support only whole-submission attribution. [Stage timings][stages] · [Streaming control][stream]

**An answer to the eight-code question.** Quantized SKINNY already calls `load8Codes` once per eight weights per output column, outside its loop over activation rows. It loads the sub-block scales once per unit. Profile the single-token path using fixed work and rotating weights, with matched stream and arithmetic controls. Look at unpack/scale cost, dependent arithmetic and the reduction barriers before calling it arithmetic-bound or porting the standalone unpack optimization. [SKINNY kernel][shader] · [Code loader][loader]

**Power and external controls.** The existing 20-minute result is valid for AC Automatic. The late drop and the coarse “fair” thermal reading leave its physical cause and longer-term rate open. For typical sustained use, extend **Automatic** to 60 minutes with the same duty cycle, a matched starting condition, elapsed-time bins and an explicit final 10-minute window. If Larry wants High Power characterized, run it separately under matched conditions and record the setting. A different power mode changes the question. For an outside baseline, run local `llama-bench` as soon as a suitable checkpoint is available, recording model hash, per-tensor quantization mix, prompt length, KV precision, context, offload and build. NNJava can later use the same artifact and token IDs for teacher-forced logits and caller throughput. A published Llama 2 7B Q4_0 result cannot establish a percentage deficit for a different synthetic stack and Q4K format. [Environment][env] · [Soak windows][soak] · [Model prerequisites][report]

## Production decision

Design the explicit permission to reconstruct weights in FP16 now. Require finite-range eligibility tied to the actual packed weights, preserve reproducible mode, and test scratch acquisition/fallback and lifetime. Before publishing the composite contract, exercise rounded-weight CPU references through the public entry with the actual epilogues. The current product gate samples a common sanity bound against **unrounded** reconstructed weights. Its guard check covers the trailing output region. The direct/resident stack bitwise check covers the reconstructed down-projection weights and full **layer-zero** output at the tested prompts. A real-model comparison with distinct layer weights supplies separate evidence for model quality. [Routing check][probe] · [Stack parity check][stack] · [Prior API review][prior]

**Order of work:** fix the evidence and the dense selector, test the batched/split quantized control and shape-specific Q6K correction, then freeze opt-in cutoffs against the winners. Acquire the real-model baseline when its checkpoint is available. Use a longer soak to answer the sustained-performance question independently of those changes.

[report]: benchmarks-1.15-step5.md
[manifest]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/manifest.jsonl
[tests]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/conformance.txt
[routed]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/routed-stack-raw-pass.csv
[stackdata]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/stack-raw-pass.csv
[soak]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/soak-summary.md
[soakraw]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/soak-raw.csv.gz
[stages]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/decode-stages.txt
[trace]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/decode-raw-pass.csv
[env]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/environment.json
[held]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/heldout-summary.csv
[analyzer]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/analysis/route.py
[matrix]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/routing-matrix.csv
[validation]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/validation-matrix.csv
[frozen]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/frozen-decisions.md
[rawroute]: https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step5/routing-raw-product.csv.gz
[step2]: benchmarks-1.15-step2.md
[stream]: ../benchmarks-1.14.1.md
[prior]: benchmarks-1.15-step3-review.md
[dense]: ../../dynamis-gpu-primitives/src/main/java/org/dynamisengine/gpu/primitives/GemmF16.java
[qgemm]: ../../dynamis-gpu-primitives/src/main/java/org/dynamisengine/gpu/primitives/QuantizedGemm.java
[shader]: ../../dynamis-gpu-primitives/src/main/slang/gemm_q_skinny_body.slang
[loader]: ../../dynamis-gpu-primitives/src/main/slang/gemm_q_common.slang
[epilogue]: ../../dynamis-gpu-primitives/src/main/slang/gemm_epilogue.slang
[probe]: ../../dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/PerfProbeConformance.java
[stack]: ../../dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/TransformerBlockConformance.java
