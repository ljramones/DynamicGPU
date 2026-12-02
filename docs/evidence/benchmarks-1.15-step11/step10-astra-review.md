# DynamisGPU Step 10 review and recommended Step 11 run

**Decision.** Keep FP16 weight reconstruction opt-in for 512-row prefill on the qualified NNJava path. Keep ordinary checked decode as the control. For Step 11, measure and optimize the packed Q4_K feed-forward up and gate projections at one activation row. Judge any change by the milliseconds it saves per complete advancing decode token.

## What the matched run establishes

| Warmed workload on the 40-core M4 Max | NNJava | llama.cpp | Extra NNJava elapsed time |
|---|---:|---:|---:|
| 512-token prefill, last logit row returned | 700.26 tok/s | 764.72 tok/s | 61.63 ms/prompt |
| 128 advancing decode tokens after a 4,096-token prefix, full logits returned each step | 47.22 tok/s | 75.84 tok/s | 7.99 ms/token |

The comparison covers the same GGUF, all 32 distinct layers, FP16 KV, the same input IDs and the same host-visible outputs. The accepted token ledgers match all 4,224 frozen IDs. I recomputed all three logit comparisons from the FP32 arrays. At all nine positions, packed NNJava, reconstructed-prefill NNJava and llama.cpp chose the same top token and the same set of ten leading tokens out of 128,256. The largest candidate-versus-reference RMS difference was 0.03352 logits (rounded up), and the largest KL divergence was 0.000262 nat (rounded up).

In the four same-process NNJava pairs, prefill reconstruction lifted throughput from 303.15 to 745.62 tok/s, a 2.46× aggregate speedup and 1.002 seconds saved per prompt. Decode was essentially unchanged at 48.03 → 48.06 tok/s. The separate final head-to-head establishes the 91.6% prefill and 62.3% decode throughput figures. It used four warmed pairs on one teacher-forced documentation sequence. All nine sampled reference top tokens led the runner-up by at least 1.03 logits. Before widening the precision policy, include a second independent sequence and positions with closer top-token margins.

## Why up and gate come first

The complete-token decode gap was 7.85–8.10 ms across the four pairs. The 11.74 ms Q4_K figure measures NNJava's labelled dispatches across 192 layer products. It comes from a separate four-position profile whose ordinary controls averaged 26.64 ms/token, versus 21.18 ms in the final duel. A matched reference measurement by role would establish how much of the observed gap each product explains.

The checkpoint geometry gives the following weight inventory per decode token. For these aligned dimensions, Q4_K uses 144 packed bytes per 256 weights. Logical bytes count each packed weight once. They describe work and do not measure DRAM traffic.

| Q4_K layer projection | Calls/token | Packed GB/token, decimal | Share of Q4_K layer bytes |
|---|---:|---:|---:|
| Feed-forward up and gate | 64 | 2.114 | 62.9% |
| Attention Q and O | 64 | 0.604 | 18.0% |
| Feed-forward down, Q4_K layers | 16 | 0.528 | 15.7% |
| Attention K and Q4_K V | 48 | 0.113 | 3.4% |
| **Total** | **192** | **3.360** | **100%** |

Both up and gate read a 14,336 × 4,096 Q4_K matrix in every layer. The existing gate epilogue already applies SiLU and multiplies by the up result. Combining dispatches would still read two distinct matrices. Compare any fusion with a tuned single-product kernel to distinguish dispatch savings from faster processing of the weights. Keep Q4_K down separate because its inner dimension is 14,336. The other 16 down projections use Q6_K.

## Step 11 for Codex

1. **Measure the real roles.** Tag Q, K, V, O, up, gate and down by role, format, shape and epilogue. Retain the separate vocabulary head. Use the same advancing tokens on stock and candidate, rotate through the checkpoint's actual layer weights, and interleave profiled passes with ordinary controls. Report µs/call, calls/token, ms/token and effective packed GB/s. Where practical, time the corresponding llama.cpp products or feed-forward block under matching output and epilogue conditions.
2. **Test one packed, single-row kernel candidate.** Start at M=1, N=14,336, K=4,096. Use the unmodified SKINNY path as the control. Preserve the existing accuracy and reproducibility contract, including the FP16 up intermediate if combining up and gate. If the role timings point elsewhere, choose the role with the largest measured recoverable ms/token. Keep the validated prefill route fixed throughout.
3. **Accept against the full model.** Check per-product outputs, rerun the frozen full-vocabulary gate, then run the unprofiled 4K-prefix/128-token comparison in counterbalanced order. Report absolute latency saved and the spread across runs. As a planning yardstick, gaining 50 tok/s from the current 47.22 requires 1.18 ms/token. Spread across 64 up/gate calls, that is about 18.4 µs per call if all of the saving reaches the caller.

**Verification.** The supplied archive reproduced the logit gates, paired timings and profile tables. The five integrated conformance profiles passed at DynamisGPU `f379e1e`. The archived native lifetime checks each verified 512 copied bytes and four pool releases. The NNJava checkpoint runner is on the experimental branch at `d870fb5`. This review used the supplied hardware runs.
