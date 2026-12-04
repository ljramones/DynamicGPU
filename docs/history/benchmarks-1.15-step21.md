# Step 21 · Exact attention at 4K and continuous 32K decode

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamicGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

**Decision.** The selected M4 Max runtime is `102dea77`. Use the existing exact 256-key shader at 4,097–4,224 visible keys. Use exact 256-key partitions through 33,280 visible keys after a 32,768-token prefix. The qualified 24,575–24,702 interval carries forward. The scope is the 40-core M4 Max, the existing FP16 paged causal GQA configuration and the tested Llama 3.1 8B Instruct Q4_K_M checkpoint.

The matched jobs used resident weights, all 32 physical layers, identical token IDs, advancing KV state and all 128,256 FP32 logits per call. Each timed trajectory immediately followed a full warm trajectory on the same route. Prefix preparation, instrumentation, file output and checking page IDs took place outside timing. [Predeclared run](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step21/plan.md)

## 4K through the normal Java caller

| 4K-only candidate | Stock tok/s | Candidate tok/s | llama.cpp tok/s | Candidate/native | ms/token saved | ms/128 calls saved | Pair wins | Means by fresh JVM | Initial gate |
|---|---|---|---|---|---|---|---|---|---|
| Exact, four heads | 61.63 | 61.85 | 74.92 | 82.6% | +0.057 | +7.4 | 7/8 | +0.042 / +0.073 | Pass |

The 4K-only gate required at least seven of eight faster complete responses and positive mean savings in both JVMs. Physical page order and full logits had to match. The independent matched native control provides a throughput reference for each run. [4K-only and mixed-depth evidence](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step21/short/findings.md)

The clean mixed-depth confirmation used four matched public responses per depth, in six separately resident Java/native arms. The 32K continuation contains 128 calls; stock and candidate take Step 20’s existing 32K route over this entire control.

| Clean package | Occupied keys | Stock tok/s | Candidate tok/s | Native tok/s | Candidate/native | ms/token saved | Wins | 4K confirmation |
|---|---|---|---|---|---|---|---|---|
| 4K exact + late 32K | 4096 | 51.11 | 51.56 | 59.08 | 87.3% | +0.170 | 3/4 | Pass |
| 4K exact + late 32K | 32768 | 31.32 | 31.21 | 34.86 | 89.5% | -0.113 | 2/4 | Control |

The exact shader can skip bounds checks over 16 complete 256-key partitions throughout 4,097–4,224. The seventeenth partition contains 1–128 keys. At 4,096, stock uses 32 splits of 128 keys. Prefix preparation and kernel timings are reported independently from decode latency.

Exact, four heads compared 2,129,920 FP16 outputs per arm across two seeds and linear and fragmented page maps. The isolated fixtures cover both interval boundaries and were checked against an independent CPU reference. Mutable recording tests covered public outputs and raw dispatch parameters.

| Isolated candidate | Page map | Timing mode | GPU wins | Candidate/stock GPU | Main ratio | Combine ratio |
|---|---|---|---|---|---|---|
| Exact, four heads | linear | ordinary | 9/12 | 0.942 | — | — |
| Exact, four heads | linear | profile | 8/12 | 0.930 | 0.925 | 0.965 |
| Exact, four heads | fragmented | ordinary | 9/12 | 0.946 | — | — |
| Exact, four heads | fragmented | profile | 8/12 | 0.948 | 0.943 | 1.000 |

The exact 4K route cleared its initial and packaged gates. The conditional two-head workgroup experiment stayed unmeasured.

## 32K in one resident model

Both prompts used one model, one session and both warmed pipelines per JVM. Each prompt ran four blocks in each of two fresh JVMs. Each block contained one real pair and one blinded stock/stock pair in balanced order. The primary endpoint was unadjusted time over calls 129–512. Both settings used the existing exact shader for calls 1–128. Each observation below is a paired response; individual tokens are not independent trials. [Frozen 32K protocol and blinded pair schedule](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step21/long/protocol.md)

| Prompt | Calls | Stock ms/token | Extended ms/token | ms/token saved | Pair wins | Mean by JVM | Sham median absolute ms | Real minus sham ms |
|---|---|---|---|---|---|---|---|---|
| Original | 1-128 | 30.740 | 30.592 | +0.147 | 3/8 | -0.249 / +0.544 | 0.363 | -0.337 |
| Original | 129-256 | 32.035 | 30.914 | +1.121 | 7/8 | +0.858 / +1.383 | 0.877 | +0.799 |
| Original | 257-384 | 32.432 | 31.059 | +1.373 | 8/8 | +0.983 / +1.762 | 0.374 | +0.776 |
| Original | 385-512 | 32.185 | 31.116 | +1.069 | 6/8 | +0.707 / +1.431 | 0.519 | +0.959 |
| Original | 129-512 | 32.217 | 31.030 | +1.187 | 8/8 | +0.849 / +1.525 | 0.234 | +0.845 |
| Original | response | 31.849 | 30.922 | +0.927 | 8/8 | +0.574 / +1.280 | 0.326 | +0.549 |
| Independent | 1-128 | 31.234 | 31.234 | +0.000 | 3/8 | +0.455 / -0.455 | 0.304 | -0.133 |
| Independent | 129-256 | 32.328 | 31.499 | +0.829 | 7/8 | +1.109 / +0.549 | 0.526 | +0.642 |
| Independent | 257-384 | 32.324 | 31.454 | +0.871 | 7/8 | +1.425 / +0.316 | 0.202 | +0.694 |
| Independent | 385-512 | 32.026 | 31.409 | +0.617 | 7/8 | +1.027 / +0.207 | 0.273 | +0.426 |
| Independent | 129-512 | 32.226 | 31.454 | +0.772 | 7/8 | +1.187 / +0.358 | 0.264 | +0.587 |
| Independent | response | 31.980 | 31.400 | +0.579 | 7/8 | +1.004 / +0.154 | 0.263 | +0.407 |

| Prompt | Primary | Timing criteria missed | Stock tok/s, 512 calls | Extended tok/s, 512 calls | Sham signed mean, tail | Sham max absolute, tail | Net positive, tail | Randomization p, tail |
|---|---|---|---|---|---|---|---|---|
| Original | Pass | All passed | 31.40 | 32.34 | +0.343 | 1.882 | 7/8 | 0.083 |
| Independent | Pass | All passed | 31.27 | 31.85 | +0.185 | 0.933 | 7/8 | 0.083 |

The secondary real-minus-sham statistic subtracts the signed same-block stock/stock difference. The one-sided randomization calculation uses the 36 assignments preserving the real-first balance within both JVMs. The independent native logit criteria are inherited through the frozen Step 20 vectors. The 512-call A/B study used no fresh llama.cpp process.

Fresh, separately packaged 32K confirmations

| Prompt | Clean package | Tail wins | Tail ms saved | Whole ms/token saved | Frozen vectors | Gate |
|---|---|---|---|---|---|---|
| Original | 4K exact + late 32K | 4/4 | +0.742 | +0.521 | 1026/1026 | Pass |
| Independent | 4K exact + late 32K | 4/4 | +1.046 | +0.835 | 1026/1026 | Pass |

## Numerical and dispatch checks

| 32K primary | Full stock-matching logits | Captured vectors | Physical page maps |
|---|---|---|---|
| Original | 2052 | 2052 | Pass |
| Independent | 2052 | 2052 | Pass |

Each 512-token trajectory added eight 64-token physical pages. The harness checked the ordered page maps outside timing, including each append in untimed captures. At 32K, all candidates were scored against the frozen stock vectors; both stock and the frozen native comparison include the previously documented near tie at position 33,048. [Independent reconstruction of timing and output ledgers](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step21/long/findings.md)

The Metal bridge in untimed runs checked the compiled entry point, command label, parameter block, grid, thread count and every output hash. Mode 0 is the deployed rule, 1 enables exact at 4K, 2 enables exact in late 32K, 4 selects the two-head experiment, and −1 uses an unmodified clean package. Rows in execution order within a fixture also show the switch back to stock. [Native instrumentation and checks](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step21/dispatch/run.py)

| Fixture | Package | Mode | Full vectors | Ordinary | Exact | Two-head | Combine |
|---|---|---|---|---|---|---|---|
| edge4 | bench | 0 | 131 | 4160 | 0 | 0 | 4160 |
| edge4 | bench | 1 | 131 | 64 | 4096 | 0 | 4160 |
| edge4 | bench | 0 | 131 | 4160 | 0 | 0 | 4160 |
| independent32 | bench | 0 | 513 | 12288 | 4096 | 0 | 16384 |
| independent32 | bench | 2 | 513 | 0 | 16384 | 0 | 16384 |
| independent32 | bench | 0 | 513 | 12288 | 4096 | 0 | 16384 |
| legacy32 | bench | 0 | 513 | 12288 | 4096 | 0 | 16384 |
| legacy32 | bench | 2 | 513 | 0 | 16384 | 0 | 16384 |
| legacy32 | bench | 0 | 513 | 12288 | 4096 | 0 | 16384 |
| short4 | bench | 0 | 129 | 4096 | 0 | 0 | 4096 |
| short4 | bench | 1 | 129 | 0 | 4096 | 0 | 4096 |
| short4 | bench | 0 | 129 | 4096 | 0 | 0 | 4096 |
| edge4 | both | -1 | 131 | 64 | 4096 | 0 | 4160 |
| independent32 | both | -1 | 513 | 0 | 16384 | 0 | 16384 |
| legacy32 | both | -1 | 513 | 0 | 16384 | 0 | 16384 |
| short4 | both | -1 | 129 | 0 | 4096 | 0 | 4096 |

All five conformance profiles ran on the selected clean revision. Its changed packaged runtime and kernel entries match the corresponding Maven build byte for byte.

| Profile | Reported | Skipped by profile | Errors | Failures |
|---|---|---|---|---|
| portable | 604 | 300 | 0 | 0 |
| metal | 604 | 172 | 0 | 0 |
| moltenvk | 604 | 174 | 0 | 0 |
| lavapipe | 192 | 19 | 0 | 0 |
| cross | 4 | 0 | 0 | 0 |

## What to carry forward

The initial exact 4K route saved 0.057 ms/token, or 7.4 ms per 128-token answer. The matched stock-to-90% gap was 1.395 ms/token. One of the seven positive pairs differed by just 36 ns/token. Isolated kernel medians are useful for locating work; fresh complete-response timings determine promotion.

On the selected clean package, the 4K confirmation saved 0.170 ms/token (21.8 ms per response). Its same-block throughput was 87.3% of native. The reference throughput moved between the 4K-only and mixed schedules, so the stock/candidate wall-time difference is the more directly transferable comparison.

On the original 32K prompt the real late-call saving was +1.187 ms/token, with 8/8 wins. The blinded stock/stock control differed by a median absolute 0.234 ms/token. The primary timing result uses the unadjusted caller measurements.

On the independent 32K prompt the real late-call saving was +0.772 ms/token, with 7/8 wins. The blinded stock/stock control differed by a median absolute 0.264 ms/token. The primary timing result uses the unadjusted caller measurements.

A future 4K kernel trial can compare two workgroups per KV head directly against the newly qualified four-head route. Judge it on the incremental saving over this package, with the same 128-token public call sequence and frozen outputs.

## Reproduction and interpretation

The compact evidence includes token-level durations, pair schedules, environment and package seals, diagnostics and SHA-256 manifests. The full local archive retains vectors, physical-page records, transcripts and package artifacts. [Complete evidence manifest](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step21/SHA256SUMS) · [Hardware job timeline](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step21/runs/job-timeline.csv)

The first candidate-only mock test used the wrong expected split at 4,096 keys. The expectation was corrected to 32 partitions of 128 before GPU timing began. The old mock log and final passing checks are preserved.

All GPU stages used one OS lock file. The first 4K comparison released its original stage lease directly to the continuously locked overnight controller, which held the same lock until final qualification finished. The job timeline verifies zero overlapping hardware jobs.

The operational attempt 021-audit4-edge exited 1. The Java diagnostic read the combine count as the visible length after the new two-head counter shifted the receipt layout. The Metal receipt itself was valid. The Java index was corrected and the entire untimed audit restarted. Model timings use the ordinary Metal bridge and are unaffected. The accepted retry is recorded separately.

The operational attempt 022-audit4-normal exited 1. The Java diagnostic read the combine count as the visible length after the new two-head counter shifted the receipt layout. The Metal receipt itself was valid. The Java index was corrected and the entire untimed audit restarted. Model timings use the ordinary Metal bridge and are unaffected. The accepted retry is recorded separately.

The operational attempt 035-audit32-original exited 1. The Java diagnostic read the combine count as the visible length after the new two-head counter shifted the receipt layout. The Metal receipt itself was valid. The Java index was corrected and the entire untimed audit restarted. Model timings use the ordinary Metal bridge and are unaffected. The accepted retry is recorded separately.
