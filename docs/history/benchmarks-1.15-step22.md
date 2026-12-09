# Step 22 · Pinned decode comparison and long-context inference research

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

## Single-request decode on the M4 Max

Historical NNJava ran the Step 10 class files with their original Metal resources. Current NNJava ran the selected Step 21 package. All three resident engines read the same Llama 3.1 8B Instruct Q4_K_M checkpoint and identical teacher-forced token IDs. Each synchronous call returned 128,256 FP32 logits. Observations are six balanced, paired complete responses per workload, from one set of resident processes per prompt. Timing excludes model load, prefix preparation, and disk output. Each timed response followed a full warm response on the same engine.

| Occupied prompt | Calls | Step 10 tok/s | Step 21 tok/s | llama.cpp tok/s | NNJava gain | Current/native | Whole response saved | Step 21 wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 4K | 128 | 48.93 | 62.01 | 77.85 | +26.7% | 79.7% | 552 ms | 6/6 |
| Original 32K | 512 | 27.05 | 30.89 | 34.39 | +14.2% | 89.8% | 2352 ms | 6/6 |
| Independent 32K | 512 | 27.08 | 30.46 | 33.78 | +12.5% | 90.2% | 2097 ms | 6/6 |

On the 4K workload the measured gap to native fell from 7.593 to 3.280 ms/token. That closes 56.8% of the original gap in this run. The previously quoted 31% throughput increase compared separate historical sessions. These paired results provide the cumulative figure for this machine and checkpoint. The 32K rows include fresh 512-token native responses.

| Occupied prompt | Step 10 vs native pass | Step 21 vs native pass | Step 21 top token equal | Step 21 worst KL (nats) | Frozen hashes equal |
|---|---:|---:|---:|---:|---:|
| Original 4K | 129/129 | 129/129 | 129/129 | 0.000633 | 263/263 |
| Original 32K | 513/513 | 513/513 | 513/513 | 0.000031 | 1026/1026 |
| Independent 32K | 513/513 | 513/513 | 512/513 | 0.001017 | 1026/1026 |

Step 10 and Step 21 returned bit-identical complete vocabulary vectors at 1,155/1,155 positions. On the independent 32K sequence, one near-tie yielded a different top token in native, within the frozen gate.

GPU revisions were Step 10 `f379e1e2e857` and Step 21 `102dea77528b`. llama.cpp used `b1b770d90d94`. Numerical acceptance checks finiteness, RMS ≤0.15, max absolute difference ≤1, KL ≤0.01 nat, and each top token's rank in the other vector ≤5. [Schedules, traces and per-window comparisons](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step22/pinned/findings.md)

## Four conversations sharing a 32K document

Both attention routes read the same paged FP16 keys and values. Four forked requests share 512 physical pages and receive private suffix pages. The candidate transposes the queries, runs matrix attention on the shared prefix, and combines its FP32 output and log-sum-exp with the private suffix for each request. All three operations are timed. No second KV representation is materialized. The runtime selects stock for a single request or unrelated prefixes.

In the two-layer synthetic primitive probe the shared route won all 24 paired rounds. Median synchronous attention wall time fell 32.1% on linear pages and 34.0% on shuffled pages. Of 65,536 candidate half-precision values on the shared fixtures, 16,686 differed from stock. Both routes passed the independent FP64 reference checks over all 294,912 scalars, including controls. [Primitive protocol, schedules and checks](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step22/shared-prefix/findings.md)

The full-checkpoint follow-up used an experimental four-request adapter. Both arms used the same resident model, 32 physical layers and four real vocabulary projections per batch. Four co-arriving requests each consumed 24 advancing token IDs after forking the same independent prompt. Each fork retained the original 512 physical pages and wrote to its own private suffix. This is an experimental measured serving pattern; the production checkpoint adapter still exposes one live session.

| Real four-request model | Output tok/s, aggregate | Complete response, all 96 outputs | Median hot first logits | p95 subsequent synchronous call per user |
|---|---:|---:|---:|---:|
| Batched stock | 41.35 | 2321.5 ms | 98.8 ms | 108.0 ms |
| Shared prefix | 53.24 | 1803.2 ms | 74.0 ms | 79.4 ms |

Whole-response saving averaged 518.3 ms per group of four responses, with 6/6 faster pairs. The single cold 32K prefill on the resident model took 100.43 s. Hot first-logit latency includes creating four forks and returning four complete vocabulary vectors after their first supplied tokens. Each batch delivers four outputs at the same instant. Cold model loading, sampling, queuing between independent arrivals and tokenization are outside this experiment.

| Full-output comparison | Passed | Top token equal | Bit identical | Max KL (nats) | Maximum logit difference |
|---|---:|---:|---:|---:|---:|
| Batched stock vs individual sessions | 96/96 | 96/96 | 0/96 | 0.000014 | 0.0460 |
| Shared prefix vs batched stock | 96/96 | 96/96 | 0/96 | 0.000020 | 0.0284 |
| Shared prefix vs individual sessions | 96/96 | 96/96 | 0/96 | 0.000016 | 0.0359 |

All three comparisons met the predeclared model-level numerical checks on this fixture. Additional independent prefixes and close-token prompts would be needed to qualify an optional multi-session route.
The original single-session vectors were checked on all four teacher-forced branches, with 25 positions also tied to the archived Step 21 public route. [Model protocol](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step22/four-requests/protocol.md) · [Paired model timings](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step22/four-requests/arrivals.csv) · [Logit metrics](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step22/four-requests/summary.json)

## Independent four-question confirmation

A fresh process tested four separately tokenized questions on one shared 32K document. Each question asks for a different planted record. The first output includes the per-request work required to ingest the private question. All four paths use actual model logits.

| Four-question workload | Aggregate output tok/s incl. questions | Aggregate tok/s after first output | Median private ingestion (ms) | Median hot first logits (ms) | p95 subsequent completion interval (ms) |
|---|---:|---:|---:|---:|---:|
| Batched stock | 26.10 | 44.44 | 1513.0 | 1608.4 | 93.5 |
| Shared prefix | 30.33 | 57.91 | 1502.2 | 1574.2 | 72.9 |

The shared route won 6/6 paired complete responses. Shared vs batched stock passed 96/96 full-vocabulary checks, choosing the same top token at 96/96 positions. [Question texts, solo comparisons, gold ranks and per-pair results](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step22/four-requests/fact-test/findings.md)

## Can conservative summaries avoid long-context KV reads?

The observer recorded real post-RoPE queries and FP16 keys and values at all 32 layers. Each of three 32K prompts supplied two real decode positions, giving 6,144 query-head observations. The third prompt placed a unique codeword at token 128. Capture downloads were outside timed decode. The CPU used per-page coordinate extrema to upper-bound the softmax mass that could be omitted. The traffic estimate charges the actual union across the four query heads sharing each KV head, as well as the summary and page table. Fixed-budget and dense-information controls distinguish a weak bound from the information available to an oracle.

| 32K prompt | Conservative useful bytes / dense | Heuristic 25% useful bytes / dense | Max relative L2, CPU dense vs Metal |
|---|---:|---:|---:|
| Original | 1.0158× | 0.3907× | 0.0385% |
| Independent | 1.0158× | 0.3726× | 0.0418% |
| Early fact | 1.0158× | 0.3908× | 0.0360% |

Stock ranked the expected codeword at 1. The tested conservative design missed its predeclared gate. Retain dense exact attention. A smaller fixed page budget can reduce estimated reads but has a different error contract.

The byte ratios reflect the CPU replay of this specific metadata design. They exclude GPU caching, physical transactions and metadata construction. The replay did not run an approximate model through the later layers; model-logit fidelity and GPU speed cannot be inferred from the page budget. [Per-head accuracy, byte accounting and retrieval audit](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step22/selective-kv/findings.md)

## Execution and review

All GPU stages used the same advisory lock on the 40-core M4 Max. The research harnesses use isolated classes and packages. The shipping runtime remains Step 21. The compact packet holds the receipts, schedules, metrics, shader, tested code and raw-data hashes. The local raw directory also contains the captured FP16 caches and FP32 output vectors. [Campaign protocol](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step22/campaign/plan.md) · [Lock receipt](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step22/campaign/lock.json)

The shared-prefix experiment builds on the attention decomposition in Hydragen. The selective-read experiment tests a coordinate-extrema page summary and an omitted-mass bound against hardware captures. It is a narrower feasibility screen than RefineKV’s clustering and refinement algorithm. [Hydragen](https://arxiv.org/abs/2402.05099) · [RefineKV](https://arxiv.org/abs/2611.28171)
