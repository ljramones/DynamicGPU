# Step 11 — Real-checkpoint feed-forward decode on Metal

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

**Keep the stock packed single-row Q4_K kernel for feed-forward up and gate.** We tested sharing activation sums across lanes. It preserved every checked output and slowed both projections in two independent processes. On the independent confirmation, ordinary decode moved from **45.43 to 44.99 tok/s**. The candidate lost all four paired 128-token trajectories and added **0.219 ms/token** on average. The isolated measurements predicted a 0.256 ms cost across the 64 calls. In the initial run the candidate won one of four pairs, with substantial speed drift in the common prefill control. The kernel is preserved on a local experimental branch.

Step 10's head-to-head remains the baseline for NNJava versus llama.cpp on this checkpoint. With 512-row FP16 reconstruction explicitly enabled, NNJava achieved **700.26 versus 764.72 tok/s** for prefill (91.6%) and **47.22 versus 75.84 tok/s** for advancing decode at 4K (62.3%). The 512-token reconstruction path changes weight rounding, and its real-model output agreement covers one sequence. Keep it opt-in. The candidate measured here changes only single-row decode. [Original Step 10 review and Step 11 question](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/step10-astra-review.md)

The historical target of 50 tok/s requires 20 ms per complete token. At Step 10’s 21.18 ms, closing the difference solely within up/gate would have required 18.4 µs per call across 64 calls. The same target is farther away for both contemporaneous controls. Cross-session throughput varies, so within-process comparisons determine the kernel decision.

## What changed in the measured calls

The experimental shader precomputes the Q4_K minimum-correction sum of each group of 32 FP16 activations in its original order. A 256-thread group shares 128 FP32 sums through 512 extra bytes of threadgroup memory and one barrier. The packed weights, final dot-product order and epilogue each keep the stock contract. The trial guard requires a single FP16 input row, FP16 output, Q4_K weights, K=4,096, N=14,336, batch one and the observed identity or SwiGLU epilogue on native M4 Max Metal. The trial used the same warmed JVM and resident model for both arms. Both kept Step 10’s explicit reconstruction for 512-row prefill.

| Real product at position 4,096 | Stock GPU µs/call | Candidate GPU µs/call | Candidate wins | Stock wall µs/call | Candidate wall µs/call |
|---|---:|---:|---:|---:|---:|
| up | 87.08 | 89.73 | 1/12 | 99.17 | 102.34 |
| gate | 88.04 | 91.15 | 1/12 | 98.36 | 103.78 |

Each arm dispatched 32 distinct real matrices per submission. The gate applied SiLU and multiplied by the actual FP16 up output. Mean times above divide the observed batch span by 32. The control and candidate were alternated in the same rounds. [Individual measurements](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/trial-1/micro.csv) · [Per-layer bit checks](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/trial-1/engine/micro-checks.csv)

| 128 advancing steps from 4K | First arm | Stock ms/token | Candidate ms/token | Time saved, ms/token |
|---:|---|---:|---:|---:|
| 1 | stock | 21.465 | 22.109 | -0.644 |
| 2 | shared | 23.869 | 23.177 | +0.692 |
| 3 | shared | 24.915 | 25.111 | -0.196 |
| 4 | stock | 25.155 | 29.410 | -4.255 |

| Caller metric | Stock | Candidate |
|---|---:|---:|
| Pooled ms/token | 23.851 | 24.952 |
| Pooled decode tok/s | 41.927 | 40.077 |
| ms/token above the 50 tok/s yardstick | 3.851 | 4.952 |
| Prefill control, tok/s at 512 | 457.393 | 460.879 |
| Individual token median, ms | 23.300 | 23.732 |
| Individual token p10, ms | 21.249 | 21.646 |
| Individual token p90, ms | 27.227 | 29.914 |

The throughput denominator is the ordinary wall time of each entire 128-token trajectory. Individual token percentiles describe the distribution. The four paired trajectories are the independent units for comparing arms. The two arms use the same prefill implementation. A difference between their prefill control rates indicates run variation. [Trajectory times](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/trial-1/trials.csv) · [Advancing token times](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/trial-1/steps.csv) · [Decision statistics](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/trial-1/trial-summary.json)

### Independent confirmation in reverse order

The identical prefill control in the first process grew from 787 to 1,467 ms across its eight observations. We kept those results and repeated the frozen experiment in a new JVM, reversing every pair. This controls for which arm ran first. Both processes used the same checkpoint, IDs, shader and input/output checks. [Confirmation protocol](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/confirmation.md) · [Confirming raw times](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/trial-2/trials.csv)

| Run | Stock tok/s | Candidate tok/s | Stock − candidate ms/token | Candidate model wins | Up GPU µs/call, stock → candidate | Gate GPU µs/call, stock → candidate |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 41.93 | 40.08 | -1.101 | 1/4 | 87.08 → 89.73 (1/12 won) | 88.04 → 91.15 (1/12 won) |
| Confirmation | 45.43 | 44.99 | -0.219 | 0/4 | 92.09 → 94.96 (2/12 won) | 92.30 → 97.42 (0/12 won) |

Time saved per token in the four confirming pairs was -0.039, -0.331, -0.394, -0.111 ms (positive favors the candidate). The numerical and dispatch checks passed independently in both processes. [Confirming score and all four pairs](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/trial-2/trial-summary.json)

All nine retained FP32 vectors for both arms passed the frozen full-vocabulary comparison against llama.cpp. Top-1 and the top-ten set agreed at all nine. Maximum KL was 0.0002611 nats, worst logit RMS 0.03351, maximum absolute logit difference 0.21209. Between stock and candidate, all nine retained vectors matched byte for byte and all 128 advancing full-output SHA-256 digests matched. For each of the 32 layers, both 14,336-element FFN outputs matched the original graph bit for bit. At four instrumented positions, the candidate label occurred exactly 32 times on up and 32 on gate, exclusively on those roles. This checks one real sequence. [Full numerical metrics](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/trial-1/shared/agreement/positions.csv)

## What each engine spends on feed-forward decode

The checkpoint is Llama 3.1 8B Instruct Q4_K_M on the 40-core M4 Max, with 32 distinct layers. Each decode input advances the live KV cache from a 4,096-token prefix. NNJava and llama.cpp consume the same 4,224 teacher-forced IDs, use FP16 KV storage and copy all 128,256 FP32 logits into caller-owned memory. Sampling and tokenizer throughput are outside the measurement. The historical Step 10 comparison used paired engine runs and remains the head-to-head reference. [Frozen decision protocol](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/protocol.md)

For NNJava the following times are the mean of four instrumented positions in the original integrated library. The bandwidth numerator counts the packed checkpoint bytes required by each product. Device caching, other traffic and overlapping GPU intervals limit interpretation. The actual epilogue is included in each projection.

| GGUF role | Format | Calls per token | Epilogue | µs/call | GPU ms/token | Logical packed GB/s |
|---|---|---:|---|---:|---:|---:|
| attn_q | Q4K | 32 | none | 32.73 | 1.05 | 288.30 |
| attn_k | Q4K | 32 | none | 18.73 | 0.60 | 125.96 |
| attn_v | Q4K | 16 | none | 20.56 | 0.33 | 114.78 |
| attn_v | Q6K | 16 | none | 23.85 | 0.38 | 145.63 |
| attn_output | Q4K | 32 | residual | 32.59 | 1.04 | 289.55 |
| ffn_up | Q4K | 32 | none | 86.49 | 2.77 | 381.91 |
| ffn_gate | Q4K | 32 | SiLU-times-up-FP16 | 88.66 | 2.84 | 372.55 |
| ffn_down | Q4K | 16 | residual | 95.88 | 1.53 | 344.50 |
| ffn_down | Q6K | 16 | residual | 129.62 | 2.07 | 375.17 |
| vocabulary | Q6K | 1 | none-FP32-output | 959.34 | 0.96 | 453.48 |

Up and gate together read 2.114 GB of logical packed weights per token. That is 62.9% of the packed Q4_K layer weights. Their summed dispatch times were 5.605 ms, 5.575–5.661 ms across the four positions. The paired whole-token controls show that enabling tracing changed wall time by 4% to 64%. These timings rank targets. Whole-token time in the unprofiled pairs determines the decision. The initial profile was compiled while NNJava source edits were present. All 15 Java class files matched a clean rebuild of `5123be2` byte for byte. The paired trial recorded clean source revisions. [Role rows](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/profile-1/summary/projection-roles.csv) · [Matched profiling controls](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/profile-1/summary/trace-controls.csv) · [Class hashes](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/profile-1/class-verification.json)

The native GGML graph has a separate Q4_K multiply for each role and a SwiGLU operation consuming both results. At eight advancing positions we kept the three nodes together, then collected a separate measurement that fenced each node individually. Across 32 layers, native command-buffer time averaged **4.51 ms** for the joint scope (4.38–4.62 ms). In the split measurement up took **2.32 ms**, gate **2.30 ms** and SwiGLU **0.16 ms**. All 1,024 requested scopes returned usable timestamps. The 256 instrumented full-vocabulary outputs matched ordinary native outputs bit for bit. [Native timing summary](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/native-1/summary.json) · [Measured graph scopes](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/native-1/scopes.csv)

Ordinary llama.cpp averaged **12.40 ms/token (80.67 tok/s)** in one 128-token trajectory. At the eight selected positions joint fences raised native wall time by **74%**, and individual fences raised it by **144%**. At the other positions merely enabling the observer added 3.6%. Isolating a node changes scheduling and opportunities for fusion. Subtracting 4.51 ms from NNJava's 5.60 ms cannot allocate a definite share of the 7.99 ms Step 10 gap. This native trajectory was separate from the four NNJava candidate/control pairs. [Native caller times](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/native-1/tokens-wall.csv) · [Native source and method](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/native-harness/README.md) · [Byte-identical probe rebuild](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/native-1/binary-receipt.json)

## Work remaining after this run

| Priority | Topic | Next decision and evidence |
|---|---|---|
| 1 | Real-model decode | Time the existing pair of up/gate dispatches back-to-back on real layer inputs, then test whether one dispatch can compute both products and apply SwiGLU while preserving intermediate FP16 rounding. Both packed weight matrices still have to be read. Use the ordinary advancing model before adopting a change. In parallel planning, the 4K attention/KV and mixed Q4_K/Q6_K down projection warrant comparable timing, followed by a 32K trace to measure context growth. |
| 2 | Ship-ready 512-token prefill | Keep reconstruction explicitly selectable. Today it is qualified for FP16 activations and 512 rows on one checkpoint and sequence, with a range check on immutable weights, a 112 MiB scratch buffer and fallback. Add independent prompts covering small logit margins before proposing a wider default. Handle scratch lifetime across concurrent submissions before generalizing the runner's single-owner implementation. |
| 3 | NNJava's production path | In one Step 10 warm-file observation time to ready was 13.37 s in Java and 0.41 s in llama.cpp. Generalize checkpoint loading, tokenizer/model metadata and GPU session ownership. Measure time-to-first-token, model load, repacking, upload and peak memory separately. Then run sampled generation and sustained 4K/32K decode through the normal API. The experimental runner already executes all layers and the vocabulary head. |
| 4 | DynamisGPU selection qualification | Preserve the measured Q6K short-prompt fix. Qualify the remaining dense transposed-B batch-two and five-row ordinary-B cases on a fresh grid, and test BF16/batched Q6K separately. The measured 33-token exact-weight K/V split and 15/16-token MoltenVK mixed route have narrow whole-stack wins. Weight the work by the shapes real callers use. |
| 5 | Training and native Vulkan | Capture a complete training-step trace before prioritizing mixed precision, attention backward or gradient reductions. Establish a native NVIDIA Vulkan baseline on the DGX Spark before applying Apple-specific thresholds. Record supported arithmetic and matrix features on that device. |

The KV copy-on-write lifetime fix passed all five integrated suites in Step 10. Status-buffer reuse for RoPE saved 0.019 ms/token with a sign reversal across halves. The tested down-projection shuffle saved 1.3% and won 8 of 12 pairs. Checked replay remains experimental pending changing graphs, scratch ownership and submission-level fault delivery. The real-checkpoint decode comparison in this report uses ordinary checked submissions.

## Backend verification

The five full conformance profiles passed on the measured experimental revision `da9dfcd`. Each process exited zero. Profile-specific skips are counted separately. These suites use the ordinary selector. The two NNJava real-checkpoint runs explicitly enabled the experimental Metal shader and verified it was used only on the intended projections.

| Profile | Tests executed | Profile skips | Failures / errors |
|---|---:|---:|---:|
| Portable | 294 | 287 | 0 / 0 |
| Native Metal | 413 | 168 | 0 / 0 |
| MoltenVK | 416 | 165 | 0 / 0 |
| Metal–Vulkan cross-backend | 4 | 0 | 0 / 0 |
| lavapipe | 169 | 19 | 0 / 0 |

The native KV lifetime regression also observed all four pools released with all 512 copied bytes preserved on Metal, MoltenVK and lavapipe. All jobs used the exclusive benchmark lock. The default library path stays on the production implementation. [Test counts, commands and log digests](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/conformance/conformance.csv) · [Sequential run receipts](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/conformance/manifest.jsonl)

## Reproduction and audit

The raw evidence can be analyzed offline. From the extracted review ZIP, run the following commands in `DynamisGPU-Step11/`. The scores are written to a new temporary directory.

```sh
shasum -a 256 -c SHA256SUMS
audit_dir=$(mktemp -d)
python3 -B NNJava/step11/score_trial.py evidence/trial-1 --out "$audit_dir/score.json"
python3 -B NNJava/step11-mirror/score_trial.py evidence/trial-2 --out "$audit_dir/mirror-score.json"
python3 -B evidence/score_roles.py evidence/profile-1/engine "$audit_dir/roles"
```

For the native analysis, run the following in the same shell.

```sh
cp -R evidence/native-1 "$audit_dir/native"
gzip -dc "$audit_dir/native/native.log.gz" > "$audit_dir/native/native.log"
python3 -B evidence/native-harness/analyze.py "$audit_dir/native"
```

The source documents the exact Homebrew libraries, flags, scope fences and command-buffer timestamps. The review archive includes both local experiment branches and the separate report branch as Git bundles. The kernel candidate is `da9dfcd`. Its Slang-to-Metal/SPIR-V build completed successfully, and all 12 focused CPU tests passed. The stock kernels retain their original bytes. The trial Java code is `de9429a`, with the independent scorer at `89de94e` and the reversed-order confirmation at `44e2a23`. The base library is Step 10's integrated `f379e1e`. The cited build log was absent from the archived Git tree. [Run environment and revisions](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step11/trial-1/metadata.json)

Hardware reproduction needs the SHA-pinned GGUF and completed `target/classes` for API, primitives and native Metal. Build the library first, check its exit status, then run a single foreground job under `scripts/with-benchmark-lock.py`. Pass `--model` the GGUF path and `--out` a fresh directory. The NNJava driver verifies the checkpoint, token IDs, role labels and numerical gates before timing.

```sh
python3 scripts/with-benchmark-lock.py -- python3 -B "$NNJAVA/step11/run.py" trial \
  --gpu "$DYNAMISGPU" --model "$GGUF" --out "$RUN_DIR"
```

Use the real caller comparison to evaluate kernel changes. Ordinary latency spans input consumption through host-visible FP32 logits and includes the Java encode, submission, wait and copy. CPU and hardware conformance, native graph timings and isolated projection timings serve different purposes. Keep the workload description with the measured rate.
