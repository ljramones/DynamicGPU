# DynamisGPU Step 11 review and recommended Step 12 run

**Decision.** Retain stock Q4_K single-row decode. Give fused feed-forward up/gate one controlled experiment. In parallel with that engineering work, qualify the existing 512-row prefill option on independent text. Its measured one-second saving per prompt makes it the nearest opportunity to deliver a benefit to callers.

## What Step 11 established

The shared-sums candidate preserved the recorded outputs and slowed both feed-forward projections. The reverse-order confirmation gives the best estimate of the cost because the first process showed considerable drift even in the unchanged prefill control.

| Reverse-order confirmation | Stock | Shared sums | Candidate cost |
|---|---:|---:|---:|
| Isolated up, GPU time per call | 92.09 µs | 94.96 µs | 2.87 µs |
| Isolated gate including SwiGLU, GPU time per call | 92.30 µs | 97.42 µs | 5.12 µs |
| Whole 128-token trajectory, mean time per token | 22.011 ms | 22.229 ms | 0.219 ms |
| Whole trajectory throughput | 45.43 tok/s | 44.99 tok/s | 0.98% lower |

Multiplying the two isolated penalties by 32 layers predicts **0.256 ms/token**, close to the full-model observation. The candidate lost all four confirmation trajectories, whichever arm ran first. In the initial process it lost three of four. Its extra activation pass, threadgroup storage and synchronization were introduced together. The measurements settle the choice between the two implementations while leaving their individual costs unresolved.

Step 10 measured 91.6% of llama.cpp’s warmed prefill throughput and 62.3% of its decode throughput on this checkpoint and sequence. The Step 11 NNJava role trace put up and gate together at 5.605 ms/token across four positions. The jointly fenced native feed-forward region averaged 4.51 ms. Those fences raised whole-token time at the selected positions from 12.37 to 21.56 ms. That measurement cannot establish how much of the Step 10 7.99 ms gap is recoverable by changing NNJava's feed-forward code.

## How to evaluate fusion

The ordinary graph already fuses SiLU and multiplication by the up result into the gate projection. The proposed change combines the remaining two dispatches, removing **one dispatch per layer, 32 per token**. It can also avoid writing and rereading the 14,336-element FP16 up vector. Across all layers that is **1.75 MiB** of logical traffic, versus **2.114 GB** of packed up and gate weights that both implementations consume. These byte counts describe the tensors. Actual DRAM traffic depends on caches and the kernel's access pattern.

In the confirmation process the two isolated stock measurements sum to **5.90 ms/token**. Reaching 50 tok/s from that process's 45.43 would require **2.01 ms/token**, or **62.8 µs per layer pair**. If all of that came from GPU execution inside the pair and passed through to the caller, its duration would have to fall by about **34%**, implying roughly **543 GB/s** of logical packed-weight throughput. This is a scale estimate. A repeatable smaller improvement can justify a kernel.

1. **Build the correct control.** Time the existing up dispatch followed immediately by its dependent gate dispatch for each layer, in one command buffer. The Step 11 microbenchmark timed all 32 up calls together and all 32 gate calls separately using captured up values. Use actual layer activations and both distinct matrices for the fused arm. Preserve up's intermediate FP16 rounding before multiplication and the stock gate epilogue's arithmetic order.
2. **Measure the caller.** Keep ordinary checked submissions, identical opt-in prefill for both arms, a warmup per arm, matched thermal conditions and counterbalanced order. Check the per-layer gated outputs and all 128 full-vocabulary output hashes. Compare complete unprofiled decode in ms/token, report each trajectory, and repeat in a fresh process when the gain approaches run variation.
3. **Choose the next GPU target from the result.** If fusion gives little caller benefit, profile attention/KV at matched 4K and 32K contexts. The current four-position NNJava trace assigns it 3.00 ms/token at 4K. The mixed Q4_K/Q6_K down projections are another 3.61 ms/token at that depth. Context scaling can distinguish a cost that grows with history from projection work whose matrix dimensions stay fixed.

## Prefill and production qualification

Keep the 512-row FP16 reconstruction option explicit. Use a second independent sequence and a reference-selected set of close top-token decisions, including decode positions after a reconstructed prefix. Exercise the 112 MiB scratch ownership under the concurrency model the production API will expose. Keep warmed throughput, loading, first-token latency and sustained generation as separate results. The reported 13.37 s versus 0.41 s startup difference deserves phase timings for GGUF read, repack and upload before selecting a remedy.

**Evidence checked.** All 94 review-package manifest entries verified. I independently recalculated both sets of trajectory and microbenchmark timings, reproduced the NNJava role and native scope tables, and checked the five conformance logs. Those suites used the ordinary selector. Both explicit real-model trials recorded identical stock/candidate hashes at all 128 advancing positions, and the nine retained-position hashes matched the previously supplied Step 10 vectors. The compact Step 11 ZIP carries hashes and scores. The separately attached report's instructions for rescoring raw logits and using Git bundles refer to the full local archive.
