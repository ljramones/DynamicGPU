# Step 20 · Sustained decode on the M4 Max

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

**Decision.** On the qualified 40-core M4 Max, enable exact attention at 24,575–24,702 visible keys. The selected runtime is commit `e07420a8`. The original shader, FP16 KV representation and precision contract are identical to Step 19.

Ordinary decode therefore resumes at 32,897 visible keys, call 129 after a 32,768-token prefix. The timing tables below show the tested extension and its confirmation before the release decision.

## Complete advancing responses

The same resident Llama 3.1 8B Instruct Q4_K_M checkpoint produced all 128,256 FP32 logits on every call. Prefix preparation was measured separately. Model loading was outside the decode timer. The 32K workloads continue for 512 successive calls without truncating or resetting between windows. The 24K test starts at 24,574 occupied tokens and advances 128 calls across the 24,576-key boundary. Here “sustained” refers to one uninterrupted answer. These runs measured warmed inference.

| Occupied prefix | Calls | Step 19 tok/s | Extended tok/s | llama.cpp tok/s | Extended / native | ms/token to 90% | Mean response ms saved | Blocks ≥90% |
|---|---|---|---|---|---|---|---|---|
| 32K original | 512 | 31.53 | 32.29 | 36.30 | 89.0% | 0.360 | +383 | 1/8 |
| 32K independent | 512 | 31.43 | 32.41 | 36.39 | 89.1% | 0.322 | +494 | 2/8 |
| 24K independent | 128 | 35.12 | 35.98 | 40.12 | 89.7% | 0.095 | +87 | 2/8 |

Both NNJava packages use exact attention on the first 128 calls at 32K. All later windows compare the experimental selector with the deployed ordinary attention path. Each workload was timed in eight matched blocks across two fresh sets of three resident processes. Every measured response immediately followed a same-arm warm response. [Frozen complete-model protocol](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step20/model/protocol.md)

| Fixture | Calls | Step 19 ms/token | Extended ms/token | Native ms/token | Paired ms saved/token | Wins | Means by fresh set |
|---|---|---|---|---|---|---|---|
| 32K original | 1-128 | 30.827 | 30.861 | 27.386 | -0.033 | 6/8 | +0.002 / -0.069 |
| 32K original | 129-256 | 31.943 | 30.941 | 27.688 | +1.002 | 7/8 | +1.286 / +0.719 |
| 32K original | 257-384 | 32.056 | 30.955 | 27.762 | +1.102 | 7/8 | +1.358 / +0.845 |
| 32K original | 385-512 | 32.042 | 31.124 | 27.367 | +0.918 | 6/8 | +1.057 / +0.779 |
| 32K original | 129-512 | 32.014 | 31.006 | 27.606 | +1.007 | 7/8 | +1.234 / +0.781 |
| 32K independent | 1-128 | 30.838 | 30.593 | 27.237 | +0.245 | 5/8 | +0.387 / +0.104 |
| 32K independent | 129-256 | 32.166 | 30.929 | 27.530 | +1.237 | 7/8 | +1.680 / +0.794 |
| 32K independent | 257-384 | 32.103 | 30.881 | 27.513 | +1.223 | 8/8 | +1.528 / +0.918 |
| 32K independent | 385-512 | 32.161 | 31.006 | 27.637 | +1.155 | 8/8 | +1.368 / +0.942 |
| 32K independent | 129-512 | 32.144 | 30.938 | 27.560 | +1.205 | 8/8 | +1.525 / +0.885 |
| 24K independent | response | 28.472 | 27.793 | 24.928 | +0.679 | 7/8 | +0.600 / +0.759 |

The expanded 32K route required at least 7/8 wins over calls 129–512 on each prompt, a positive saving in each set, at least 6/8 wins and positive mean savings in each newly eligible window, and a positive mean saving for the full response. The first-window control permits a 1% pooled and 2% per-set slowdown. The 24K timing gate required 7/8 wins and positive savings in both sets. A range also needed to pass numerical, dispatch and conformance checks.

For a fresh prompt, the caller must also prepare the prefix. These are the two observed prefix preparation times in seconds, shown as a range per arm. Prefix preparation was outside the decode comparison.

| Occupied prefix | Step 19 seconds | Extended seconds | llama.cpp seconds |
|---|---|---|---|
| 32K original | 85.0 – 102.4 | 85.0 – 97.2 | 81.0 – 81.2 |
| 32K independent | 84.8 – 98.6 | 93.4 – 96.0 | 82.4 – 86.2 |
| 24K independent | 57.2 – 64.1 | 58.9 – 60.5 | 50.5 – 55.7 |

| Fixture | New calls or 24K seam | New windows | First-window control | Numerics | Initial admission |
|---|---|---|---|---|---|
| 32K original | Pass | 129-256 Pass, 257-384 Pass, 385-512 Pass | Pass | Pass | Pass |
| 32K independent | Pass | 129-256 Pass, 257-384 Pass, 385-512 Pass | Pass | Pass | Pass |
| 24K independent | Pass | — | — | Pass | Pass |

As a secondary check, each paired tail saving was adjusted by the saving observed in that same response’s unchanged first window. Each percentage in the control columns is the change in mean latency versus Step 19.

| Fixture | First-window change | By process set | Adjusted tail saving ms/token | Adjusted by process set | Positive pairs |
|---|---|---|---|---|---|
| 32K original | +0.11% | -0.01% / +0.22% | +1.041 | +1.231 / +0.850 | 8/8 |
| 32K independent | -0.80% | -1.25% / -0.34% | +0.960 | +1.139 / +0.781 | 7/8 |

## Fresh package confirmation

Each admitted range was rechecked with four new matched pairs and a newly opened stock/candidate runtime. The current Step 19 stock and all promoted package captures were checked at every position. Timing required positive mean savings and at least three wins. Every new 32K window had to retain a positive mean saving.

| Fixture | Package | New wins | Saving ms/token | Identical vectors | Gate |
|---|---|---|---|---|---|
| 32K original | Both intervals | 2/4 | +0.041 | 1026/1026 | Miss |
| 32K independent | Both intervals | 4/4 | +1.556 | 1026/1026 | Pass |
| 24K independent | Both intervals | 4/4 | +1.215 | 258/258 | Pass |
| 24K independent | only24 | 4/4 | +1.243 | 258/258 | Pass |

| Fixture | Package | Calls | Paired ms saved/token | Wins |
|---|---|---|---|---|
| 32K original | Both intervals | 1-128 | -1.284 | 1/4 |
| 32K original | Both intervals | 129-256 | +0.134 | 2/4 |
| 32K original | Both intervals | 257-384 | -0.480 | 2/4 |
| 32K original | Both intervals | 385-512 | +0.470 | 3/4 |
| 32K original | Both intervals | response | -0.290 | 2/4 |
| 32K independent | Both intervals | 1-128 | +0.797 | 3/4 |
| 32K independent | Both intervals | 129-256 | +0.950 | 3/4 |
| 32K independent | Both intervals | 257-384 | +1.590 | 4/4 |
| 32K independent | Both intervals | 385-512 | +2.126 | 4/4 |
| 32K independent | Both intervals | response | +1.366 | 4/4 |
| 24K independent | Both intervals | 1-128 | +1.215 | 4/4 |
| 24K independent | Both intervals | response | +1.215 | 4/4 |
| 24K independent | only24 | 1-128 | +1.242 | 4/4 |
| 24K independent | only24 | response | +1.243 | 4/4 |

The combined 32K rule required independent confirmation on both prompts. On the original prompt, the candidate saved only 0.041 ms/token over calls 129–512, won two of four pairs, and cost 0.290 ms/token over the complete 512 calls. Its unchanged first window slowed by 1.284 ms/token, and calls 257–384 slowed by 0.480 ms/token. The four-pair data do not identify why timings moved. A follow-up can vary just the selector inside one resident JVM, reuse the weights and KV buffers, restore the same prefix, and alternate complete 512-call trajectories. This would test whether the late-call saving persists when both routes share a process.

## Output agreement and live dispatches

| Fixture | Positions per capture | Stock vs candidate failures across sets | Repeatability failures | Native contract | Native top one | Worst native KL | Closest native margin |
|---|---|---|---|---|---|---|---|
| 32K original | 513 | 0 | 0 | 513/513 | 513/513 | 0.000031 | 4.54144 |
| 32K independent | 513 | 0 | 0 | 513/513 | 512/513 | 0.001017 | 0.00198 |
| 24K independent | 129 | 0 | 0 | 129/129 | 129/129 | 0.000355 | 0.00700 |

The independent 512-token continuation shares a longest span of six tokens with its occupied prefix. The original 512-token continuation already occurs in full at offset 1,837. At independent position 33,048, native ranked token 439 first by a margin of 0.00501. Stock and candidate both ranked token 832 first. KL was 0.000390 and the frozen native agreement criteria passed. Every candidate capture used the frozen sequence. The normal API returned all logits, and the compact evidence contains per-position hashes, native KL, RMS error, largest absolute error and top-token decisions. [Fixture token ledgers](https://github.com/ljramones/DynamisGPU/tree/evidence-1.15/docs/evidence/benchmarks-1.15-step20/model/fixtures)

An instrumented Metal bridge tagged the compiled function when its pipeline was created. On each live dispatch it checked the bound pipeline, command label, FP16 geometry, visible key count, split parameters and workgroup grid. Each output hash had to match the ordinary packaged capture. Auditing ran outside timing.

| Fixture | Package | Full vectors checked | Exact dispatches | Ordinary dispatches |
|---|---|---|---|---|
| 32K original | stock | 513 | 4096 | 12288 |
| 32K original | exact | 513 | 16384 | 0 |
| 32K independent | stock | 513 | 4096 | 12288 |
| 32K independent | exact | 513 | 16384 | 0 |
| 24K independent | stock | 129 | 0 | 4096 |
| 24K independent | exact | 129 | 4096 | 0 |

| Visible keys | Keys/split | Splits/KV head | Workgroups/layer |
|---|---|---|---|
| 24575 | 256 | 96 | 768 |
| 24576 | 256 | 96 | 768 |
| 24577 | 256 | 97 | 776 |
| 24702 | 256 | 97 | 776 |
| 32769 | 256 | 129 | 1032 |
| 32896 | 256 | 129 | 1032 |
| 32897 | 256 | 129 | 1032 |
| 33024 | 256 | 129 | 1032 |
| 33025 | 256 | 130 | 1040 |
| 33280 | 256 | 130 | 1040 |

Both sides of 33,024/33,025 use 256-key partitions. A new partition changes the grid from 129 to 130 splits per KV head. The number of KV heads is eight.

The narrower package was traced separately after its own timing confirmation and conformance runs.

| Selected package fixture | Full vectors checked | Exact dispatches | Ordinary dispatches |
|---|---|---|---|
| 32K original | 513 | 4096 | 12288 |
| 32K independent | 513 | 4096 | 12288 |
| 24K independent | 129 | 4096 | 0 |

The isolated check compared 10,551,296 FP16 outputs per package with an independent FP64 reference and stock, using linear and fragmented physical pages across two seeds. The replay test covered 56 public recording comparisons and 6 raw dispatch parameter mutations. [Isolated and replay evidence](https://github.com/ljramones/DynamisGPU/tree/evidence-1.15/docs/evidence/benchmarks-1.15-step20/kernels/results)

## 4K-only and mixed-depth schedules

Both schedules used the deployed Step 19 package and matched full-vocabulary 128-token responses. Eight 4K blocks per condition were collected across two fresh period sets in reversed order.

| Schedule | Occupied context | NNJava tok/s | llama.cpp tok/s | Native share | Wall gap ms/token | ms/token to 90% |
|---|---|---|---|---|---|---|
| only | 4096 | 57.85 | 69.40 | 83.4% | 2.877 | 1.276 |
| mixed | 4096 | 52.24 | 59.61 | 87.6% | 2.368 | 0.504 |
| mixed | 32768 | 31.16 | 34.69 | 89.8% | 3.272 | 0.069 |

The sparse role profiles and their ordinary timing brackets are reported separately. Only comparable groups with sufficient sampling can support a candidate for a future 4K trial. [4K timings, profiles and role-level findings](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step20/depth/findings.md)

| 4K mathematical group | NNJava GPU ms/token | llama.cpp GPU ms/token | NNJava excess ms/token | Comparable scope |
|---|---|---|---|---|
| Q/K/V projections | 2.099 | 1.730 | +0.369 | same weighted products |
| Up, gate and activation | 4.594 | 4.994 | -0.400 | same projections and SwiGLU |
| Attention | 3.024 | 1.759 | +1.265 | main and combine across layers |
| Vocabulary projection | 1.008 | 0.949 | +0.059 | full vocabulary head |
| FFN down | 2.975 | 3.115 | -0.140 | NNJava includes residual addition |
| Attention output | 1.115 | 0.883 | +0.231 | NNJava includes residual addition |

Both engines slowed in both fresh mixed-depth comparisons. The change in their relative gap reversed sign across those comparisons. The first 4K-only period reported nominal thermal state and the three later periods reported fair. The schedule, run order and hardware history cannot be separated with these two sets.

For the next 4K trial, compare the main attention dispatch and combine at 4,097–4,224 visible keys, then test one change using 4K-only complete responses. The matched profiles put attention at 3.024 ms/token for NNJava and 1.759 for llama.cpp, a 1.265 ms difference across 32 layers. The main dispatch accounted for 1.073 ms of that difference (2.691 versus 1.619 ms/token) and combine accounted for 0.192 ms. A 10% reduction in NNJava’s attention time would be about 0.30 ms/token if it reaches the caller.

## Constant page indexing

The conditional 64-token page-index experiment depended on confirmation of the expanded 32K selector. The original prompt missed that condition, so the experiment ended before GPU compilation or timing.

## Validation and evidence

Every GPU job held the shared hardware lock. The first original-prompt attempt exited before timing because its thermal logger was missing. The helper was restored, and the run was restarted from fresh processes. Both attempts and their exit codes are archived. The combined candidate passed portable, Metal, MoltenVK, lavapipe and cross-backend conformance. Where a subset was selected, its own source revision also required all five profiles. Performance figures apply to the tested Llama 3.1 8B Instruct Q4_K_M checkpoint, 40-core M4 Max and specified inputs. The evidence contains package seals, raw per-call timing ledgers, source patches, replay receipts and the individual conformance exit codes. [Evidence manifest](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step20/SHA256SUMS)

The selected primitives JAR has SHA-256 `7504a420daef9a73166d67cf60dbc2b936f023a6a57a0699a08e7112236713d5`. Its selector class matched the Maven build of the qualified source byte for byte. [Package and individual test receipts](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step20/kernels/results/verified-selection.json)

| Selected-source suite | Reported tests | Skipped by profile | Failures | Errors |
|---|---|---|---|---|
| portable | 604 | 300 | 0 | 0 |
| metal | 604 | 172 | 0 | 0 |
| moltenvk | 604 | 174 | 0 | 0 |
| lavapipe | 192 | 19 | 0 | 0 |
| cross | 4 | 0 | 0 | 0 |

To recompute the comparisons, use the eight paired blocks in each fixture’s `pairs.csv` and the four fresh pairs in each confirmation attempt. Positive paired savings mean that the candidate finished sooner. The order, complete wall time and all per-call durations are available alongside the full-vector hashes. The local raw archive includes each underlying FP32 vector and native timing log. [Initial model runs](https://github.com/ljramones/DynamisGPU/tree/evidence-1.15/docs/evidence/benchmarks-1.15-step20/model/results) · [Fresh confirmations](https://github.com/ljramones/DynamisGPU/tree/evidence-1.15/docs/evidence/benchmarks-1.15-step20/model/confirmations) · [Selection and package provenance](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step20/runs/selection.json)
