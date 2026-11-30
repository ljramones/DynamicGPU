# Step 23 · Packed private-question ingestion on M4 Max

Four requests share a 32,768-token resident prefix in the real Llama 3.1 8B Instruct Q4_K_M checkpoint. The candidate combines all private question rows up to the final token in a single checked submission. Each branch receives its own rotary positions, page table, causal attention and private writes. Both arms process each final token and all 23 following positions with the Step 22 shared-prefix decoder and identical vocabulary readback. The two fixtures used fresh JVMs, different documents, six paired responses each, and reversed opening order.

| Prompt | Private rows by user | Mean ingestion serial → packed (ms) | Mean TTFT serial → packed (ms) | Complete response serial → packed (ms) | TTFT/response paired wins |
|---|---|---:|---:|---:|---:|
| primary | 29, 27, 27, 27 | 1757.6 → 1200.2 | 1838.1 → 1282.1 | 3672.9 → 3116.6 | 6/6 · 6/6 |
| confirm | 17, 31, 46, 71 | 2120.0 → 1666.6 | 2197.5 → 1759.2 | 3942.0 → 3560.4 | 6/6 · 5/6 |

| Prompt | Median co-arrival first logits serial → packed (ms) | p95 intercompletion serial → packed (ms) | Aggregate positions/s serial → packed | Mean ingest GPU serial → packed (ms) |
|---|---:|---:|---:|---:|
| primary | 1839.6 → 1297.3 | 87.9 → 83.2 | 26.14 → 30.80 | 1743.0 → 1191.6 |
| confirm | 2208.9 → 1711.0 | 79.6 → 83.5 | 24.35 → 26.96 | 2104.1 → 1656.1 |

One synchronous call returns all four full-vocabulary arrays. Per-user first-logit times therefore coincide for simultaneous arrivals. The evidence records the individual timestamps by user without treating them as independent samples. Main graph ingestion submissions fell from four to one, and complete-response graph submissions from 28 to 25. These counts are observed at the submit/await boundary for every measured response.

| Prompt | Comparison | Passed | Top token same | Full vectors identical | Worst KL |
|---|---|---:|---:|---:|---:|
| primary | solo-vs-stock | 96/96 | 96/96 | 0/96 | 1.57778e-05 |
| primary | stock-vs-candidate | 96/96 | 96/96 | 96/96 | 0 |
| primary | solo-vs-candidate | 96/96 | 96/96 | 0/96 | 1.57778e-05 |
| confirm | solo-vs-stock | 96/96 | 96/96 | 0/96 | 1.73883e-05 |
| confirm | stock-vs-candidate | 96/96 | 96/96 | 96/96 | 0 |
| confirm | solo-vs-candidate | 96/96 | 96/96 | 0/96 | 1.73883e-05 |

In these tables stock denotes serial question ingestion followed by Step 22 shared decode. Candidate uses packed question ingestion followed by the very same decoder. Solo is the normal individual stock graph. Top-token agreement compares the models to one another; expected-codeword rank is reported separately.

- primary: copper (rank 1), velvet (rank 1), maple (rank 1), silver (rank 1). Perturbing a late private token passed all 224 expected last-layer KV-row and output comparisons. The three unaffected users retained all checked KV bytes and their next full logits. The changed user's earlier K/V stayed bit-identical while both final K/V rows and its next logits changed.
- confirm: olive (rank 1), marble (rank 1), amber (rank 1), silk (rank 20). Perturbing a late private token passed all 334 expected last-layer KV-row and output comparisons. The three unaffected users retained all checked KV bytes and their next full logits. The changed user's earlier K/V stayed bit-identical while both final K/V rows and its next logits changed.

### Load-history deviation

The first primary JVM overlapped model-file downloads and hashing during its opening portion. It recorded 480.8 ms mean first-logit savings and 6/6 wins. The headline uses the fresh, independently rerun primary JVM after those operations ended. Both run ledgers are retained.


The primary serial and solo outputs matched 193/193 archived Step 22 vectors, including the common prefix.

## Staggered arrivals

Four users arrived 0, 50, 100 and 150 ms after the first request. The serial arm started each private append as soon as eligible; the packed arm waited for the fourth arrival before submitting. Downstream decode still returned all four vectors together.

| Scheduled arrival (ms) | Serial median first logits from arrival (ms) | Packed median first logits from arrival (ms) |
|---:|---:|---:|
| 0 | 2040.8 | 1613.8 |
| 50 | 1990.8 | 1563.8 |
| 100 | 1940.8 | 1513.8 |
| 150 | 1890.8 | 1463.8 |

Complete group time averaged 3652.4 vs 3265.1 ms. Packed won 6/6 first-logit pairs and 6/6 complete pairs. All 289 full outputs matched the simultaneous confirmation. The timed schedule represents one possible admission policy.

## Decision

Both frozen simultaneous gates passed. The packed append warrants a guarded multi-session integration and a wider serving workload. The shader and model adapter exercised here are experimental; this run does not publish a production route.

The model generated ordinary full-vocabulary next-position scores for teacher-forced tokens in one process per fixture. No queueing load, GPU contention simulation, stochastic sampling, or second device was included. Source, input ledgers, raw per-pair timings, isolation tests and output digests are in the evidence ZIP. Full FP32 vectors are kept locally.
