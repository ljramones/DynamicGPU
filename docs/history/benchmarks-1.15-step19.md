# Step 19 · Long-context attention on the 40-core M4 Max

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

**Decision.** Adopt the exact 256-key full-partition specialization in the qualified Metal decode path. The 512-key route won three of eight pairs on the original prompt and missed the timing gate. It remains experimental.

In the eight-pair comparisons, exact 256 saved 148 ms on the original 128-token response and 160 ms on the independent one. The separate final-package confirmations saved 107 and 130 ms respectively. The paired runs reached 90.4% and 89.2% of the contemporaneous native throughput. These percentages apply to the real checkpoint, prompts and occupied context depths tested here.

## Packaged decode on the real checkpoint

Each cell uses wall time through the final full-vocabulary readback on a 128-token response. Model load and prefix preparation were timed separately. The control uses the Step 18 specialized down and K/V projections and batched RoPE checks. Native is the pinned llama.cpp Metal build. All measurements used the same Llama 3.1 8B Instruct Q4_K_M checkpoint on this 40-core M4 Max.

| Fixture | Arm | ms/token | tok/s | Native throughput share | ms/token above 90% budget |
|---|---|---|---|---|---|
| 32K original | stock | 31.926 | 31.32 | 87.2% | +1.005 |
| 32K original | exact | 30.771 | 32.50 | 90.4% | -0.149 |
| 32K original | wide | 32.037 | 31.21 | 86.9% | +1.117 |
| 32K original | native | 27.828 | 35.93 | — | — |
| 32K independent | stock | 32.705 | 30.58 | 85.8% | +1.535 |
| 32K independent | exact | 31.452 | 31.79 | 89.2% | +0.283 |
| 32K independent | wide | 32.071 | 31.18 | 87.5% | +0.902 |
| 32K independent | native | 28.052 | 35.65 | — | — |
| 4K original | stock | 16.359 | 61.13 | 78.4% | +2.108 |
| 4K original | exact | 16.388 | 61.02 | 78.3% | +2.137 |
| 4K original | wide | 16.206 | 61.71 | 79.1% | +1.954 |
| 4K original | native | 12.826 | 77.97 | — | — |
| 32K original, one resident graph | stock | 32.101 | 31.15 | — | — |
| 32K original, one resident graph | exact | 31.386 | 31.86 | — | — |
| 32K original, one resident graph | wide | 32.230 | 31.03 | — | — |

A negative last-column value means the arm exceeded 90% of its contemporaneous native control. Hardware clock and workload history vary across fresh sets. The paired wall time is the primary measurement.

## Paired effects and admission

| Fixture | Arm | Mean ms saved/token | Response wins | Fresh-set mean savings in ms | Timing gate |
|---|---|---|---|---|---|
| 32K original | exact | +1.154 | 8/8 | +0.895 / +1.413 | Pass |
| 32K original | wide | -0.112 | 3/8 | -0.360 / +0.136 | Miss |
| 32K independent | exact | +1.252 | 8/8 | +1.590 / +0.914 | Pass |
| 32K independent | wide | +0.633 | 7/8 | +0.860 / +0.407 | Pass |
| 4K original | exact | -0.030 | 5/8 | -0.103 / +0.044 | Pass |
| 4K original | wide | +0.153 | 7/8 | +0.197 / +0.109 | Pass |
| 32K original, one resident graph | exact | +0.715 | 10/12 | +0.791 / +0.639 | Diagnostic |
| 32K original, one resident graph | wide | -0.129 | 7/12 | -0.211 / -0.047 | Diagnostic |

The ordinary-package gate required at least seven wins in eight response pairs on **each** 32K prompt and positive mean savings in both fresh process sets. At 4K the permitted slowdown was 1% pooled and 2% in either fresh set. The separate single-graph experiment reused the same allocations, page pool and model while changing only the route. Its complete-response comparisons are diagnostic. See the frozen protocol for the balanced orders and 4K repeat provision. [Complete-model protocol](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step19/model/protocol.md)

## Numerical qualification

| Fixture | Arm | Bit-identical to stock /129 | Native checks passed | Native top-one matches /129 | Largest native KL (nats) |
|---|---|---|---|---|---|
| 32K original | stock | 129 | 129/129 | 129 | 0.00001 |
| 32K original | exact | 129 | 129/129 | 129 | 0.00001 |
| 32K original | wide | 1 | 129/129 | 129 | 0.00001 |
| 32K independent | stock | 129 | 129/129 | 129 | 0.00058 |
| 32K independent | exact | 129 | 129/129 | 129 | 0.00058 |
| 32K independent | wide | 1 | 129/129 | 129 | 0.00038 |
| 4K original | stock | 129 | 129/129 | 129 | 0.00063 |
| 4K original | exact | 129 | 129/129 | 129 | 0.00063 |
| 4K original | wide | 129 | 129/129 | 129 | 0.00063 |
| 32K original, one resident graph | stock | 129 | 129/129 | 129 | 0.00001 |
| 32K original, one resident graph | exact | 129 | 129/129 | 129 | 0.00001 |
| 32K original, one resident graph | wide | 1 | 129/129 | 129 | 0.00001 |

Each input sequence was teacher-forced. The evidence pins the checkpoint by SHA-256. Every position produced 128,256 FP32 logits. Gates required finite values, RMS error ≤0.15, maximum absolute error ≤1, KL ≤0.01 and reciprocal top-one-in-five. Exact also required bitwise equality to stock. The ledger records each stock/native discrepancy and each candidate/native discrepancy separately. [Per-position agreement and close-margin ledgers](https://github.com/ljramones/DynamisGPU/tree/evidence-1.15/docs/evidence/benchmarks-1.15-step19/model/results/independent32)

The independent fixture used a text passage frozen before candidate measurement. Its 128-token continuation has at most five consecutive token IDs in common with its prefix. llama.cpp predicted 65 of those tokens. Three native positions had top-two margins below 0.1. The original prompt repeated the continuation in its prefix. [Fixture and independent native oracle](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step19/fixture/findings.md)

| Position | Comparison | Native margin | Same top one | KL (nats) |
|---|---|---|---|---|
| 32805 | stock | 0.04099 | 1 | 0.000067 |
| 32805 | exact | 0.04099 | 1 | 0.000067 |
| 32805 | wide | 0.04099 | 1 | 0.000061 |
| 32876 | stock | 0.08792 | 1 | 0.000125 |
| 32876 | exact | 0.08792 | 1 | 0.000125 |
| 32876 | wide | 0.08792 | 1 | 0.000107 |
| 32878 | stock | 0.00198 | 1 | 0.000047 |
| 32878 | exact | 0.00198 | 1 | 0.000047 |
| 32878 | wide | 0.00198 | 1 | 0.000047 |

## Isolated attention and replay

Two seeds exercised every visible length from 4,096 through 4,224 and 32,768 through 32,896 on consecutive and fragmented physical pages. The first length in each interval is a diagnostic boundary. A CPU reference accumulated dot products exactly and normalized in FP64. Every FP16 output was checked against half its local FP16 spacing plus 0.000003 absolute error. The timings pair the same seed, layout and round across the six possible route orders. A ratio below one is faster.

| Occupied prefix | Page map | Variant | Median GPU time / stock | Paired wins | Changed FP16 outputs / checked |
|---|---|---|---|---|---|
| 4096 | linear | exact | 0.998 | 7/12 | 0 / 1,056,768 |
| 4096 | linear | wide | 1.001 | 6/12 | 0 / 1,056,768 |
| 4096 | fragmented | exact | 1.000 | 6/12 | 0 / 1,056,768 |
| 4096 | fragmented | wide | 0.998 | 7/12 | 0 / 1,056,768 |
| 32768 | linear | exact | 0.911 | 12/12 | 0 / 1,056,768 |
| 32768 | linear | wide | 1.014 | 0/12 | 879 / 1,056,768 |
| 32768 | fragmented | exact | 0.909 | 12/12 | 0 / 1,056,768 |
| 32768 | fragmented | wide | 1.014 | 2/12 | 879 / 1,056,768 |

The replay test changed the original recorded dispatch parameters in six ways. Its FP32 partials matched a fresh stock dispatch byte for byte. The selector guard also checks the actual bound parameters inside the new shader. The first prototype lacked that check and was replaced before timing.

## Attention time in the complete graph

The native Metal trace sampled four rotating layers per token and both attention stages in each sampled layer. Each trace sampled all 32 layers. The measurements below estimate each stage across the complete model. Ordinary responses bracketed every trace, and each profiled call checked its full output hash.

| Workload | Main attention ms/token | Combine ms/token | Profiled / ordinary wall time | Checked calls | Bracket |
|---|---|---|---|---|---|
| 4K stock | 2.837 | 0.358 | 1.039 / 1.004 | 256 | Pass |
| 32K stock, initial | 12.672 | 0.577 | 1.005 / 0.991 | 256 | Pass |
| 32K exact 256 | 12.485 | 0.715 | 0.998 / 1.008 | 256 | Pass |
| 32K wide 512 | 14.383 | 0.517 | 1.003 / 1.009 | 256 | Pass |
| 32K stock, repeat | 14.067 | 0.721 | 0.980 / 0.984 | 256 | Pass |

The baseline trace at 32K overlapped CPU shader compilation. The independent stock repeat ran after the model and candidate traces. Hardware jobs held the same exclusive lock. Complete-response wall times determine promotion.


## Package and conformance

The stock control was built with NNJava `2438b75`. The exact experiment retained 256 visible keys per split. Its complete partitions retain the original sum order and the partially filled partition uses the stock checks. The 512-key experiment retained the same KV data and shader math for each chunk, with fewer partials and a different final grouping. From 32,769 to 32,896 visible keys this gives 129 versus 65 splits per KV head, or 1,032 versus 520 main-dispatch workgroups. The logical FP16 KV payload across 32 layers averages 4.303 GB/token. Hardware memory-transfer counters were not collected.

The qualified selector is scoped to native Metal on a 40-core Apple M4 Max, 32 query heads, eight KV heads, dimension 128, one query, FP16 output, causal attention, the standard scale and 64-token paged storage, without an explicit lengths buffer. The measured range is 32,769–32,896 visible keys. It covers the first 128 successive calls after the 32,768-token prefix. The following call at 32,897 and the 4K control use stock.

A source review found that the two experimental selectors consulted the current reproducibility scope during encoding. The exact release candidate captures that setting when the primitive is created, as specified by `KitOptions`. The package records verify that its shader binaries and parameter bindings match the timed version. Only `AttentionF16.class` changed in its primitives JAR. The CPU regression fails on the experimental JAR and passes on the release candidate. The wide prototype also changes the partial-buffer capacity visible to callers replaying a mutable raw recording.

The final exact package used commit `fcc9bd60`. Ordinary package verification checked the chosen pipeline and full vectors on all three fixtures. On each 32K prompt, it also required a positive mean saving and at least three wins in four newly paired trajectories.

| Fixture | Bitwise vectors matched | Route check | Fresh RC wins/pairs | Mean ms/token saved | Confirmation |
|---|---|---|---|---|---|
| legacy32 | 258/258 | True | 4/4 | +0.834 | True |
| independent32 | 258/258 | True | 4/4 | +1.016 | True |
| control4 | 258/258 | True | — | — | True |

| Suite | Exact experiment | Wide experiment | Exact release candidate |
|---|---|---|---|
| portable | Pass (602 reported) | Pass (600 reported) | Pass (604 reported) |
| metal | Pass (602 reported) | Pass (600 reported) | Pass (604 reported) |
| moltenvk | Pass (602 reported) | Pass (600 reported) | Pass (604 reported) |
| lavapipe | Pass (192 reported) | Pass (192 reported) | Pass (192 reported) |
| cross | Pass (4 reported) | Pass (4 reported) | Pass (4 reported) |

## Next measurement

Qualify the next 128-token window beyond visible key 32,896, then a second occupied depth on opposite sides of a 256-key boundary. Keep the real-checkpoint logits, fragmented-page control and the same paired caller timings. This would establish whether the exact fast path can serve a wider range. The 4K result is a separate performance question.

The exclusive GPU lock serialized the native fixture capture, isolated tests, model timings, traces, replay checks and conformance suites. The compact packet contains the per-position metrics, output hashes, paired timings, fixture provenance, source patches and checked exit statuses. The local raw archive contains the full logits and conformance logs. [Evidence manifest](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step19/SHA256SUMS)
