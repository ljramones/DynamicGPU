# Step 24 · Independently delivered private questions

A single owner thread drove the packaged NNJava GGUF Metal adapter on the 40-core M4 Max. The frozen 32K field-register prefix, four uneven questions and 24 advancing token positions per user used the Step 23 token IDs. Each result included full FP32 vocabulary readback, a greedy sampled ID and delivery to a distinct client thread. The timed stream follows teacher-forced IDs so that all controls execute identical model inputs. We measured arrival-to-read latency at the client. No external load generator or network transport was included.

## Packaged opt-in serving route

Session forks share committed KV pages. A pending question owns a private copy-on-write staging sequence. Ingestion operates on the eligible private rows. Finishing the handle releases one user’s full logits and commits that session’s new position. Cancellation discards the staged sequence. The API imposes no waiting deadline. A single request or a prompt containing full 512-row chunks can take the ordinary route. The resident weights, single-thread ownership and complete 128,256-float readback are shared across controls. [Final source and API documentation](source/selected.patch) · [Benchmark protocol](source/protocol.md) · [Build and replay](source/reproduce.md)

## First client and whole response

Four blocks per scenario ran in each fresh JVM. The initial process captured actual GPU command-buffer start times. The fresh confirmation used the packaged native library and reversed arm order. Each first-user value is the median time from its own arrival to its first consumed result. Whole group is the mean time from its earliest scheduled arrival to the last of the 24 outputs being consumed. The p95 values in the raw tables describe the few measured blocks.

| Fresh JVM · arrival trace | First user independent → packed (ms) | Last arriving user independent → packed (ms) | All responses independent → packed (ms) | Whole-group paired wins |
|---|---:|---:|---:|---:|
| primary · burst2 | 519 → 748 | 1,052 → 783 | 2,581 → 2,490 | 3/4 |
| primary · burst4 | 552 → 2,054 | 2,483 → 2,148 | 5,809 → 5,413 | 4/4 |
| primary · stagger4 | 551 → 2,021 | 2,357 → 1,959 | 5,923 → 5,284 | 4/4 |
| primary · sparse4 | 495 → 601 | 1,007 → 1,203 | 5,622 → 5,641 | 2/4 |
| confirm · burst2 | 490 → 790 | 1,008 → 827 | 2,506 → 2,501 | 2/4 |
| confirm · burst4 | 568 → 2,047 | 2,575 → 2,139 | 5,705 → 5,269 | 4/4 |
| confirm · stagger4 | 520 → 2,123 | 2,321 → 2,062 | 5,508 → 5,227 | 3/4 |
| confirm · sparse4 | 514 → 597 | 1,034 → 1,123 | 5,555 → 5,386 | 3/4 |

The burst rows use a zero waiting deadline. The staggered and sparse packed rows use 150 ms; all tested alternatives are retained. During ingestion the regular control routes use one ordinary session per request. The paired serial group control holds all results for a position until the group is ready. Packed branches are delivered as each finish readback completes. The historical Step 23 control uses the archived four-user shared attention decode and releases each position to all four clients together. It ran in a separate process, so its timing comparison is descriptive. Each stored FP32 output from the previous ordinary implementation matched the new independent control at all 96 positions. [Latency distributions](analysis/latency.csv) · [Within-block savings](analysis/paired.csv) · [Per-client measurements](analysis/per-user.csv)

## Quality and boundary decisions

The aggregate private-row sizes of 511 and 512 used one packed-weight projection group each. At 513 the groups had 384 and 129 rows. The instrumented first query projection confirmed the active route. An eligible 512-token single user selected reconstruction when permitted, and stayed on packed weights under the exact policy. Across 10 boundary cases, 56/56 complete readouts met the frozen gate and 26 were bit-identical. Worst KL was 2.03476e-06 nats, worst RMS was 0.00347, and largest absolute logit delta was 0.01606. Tests included unrelated prefixes at positions 63 and 69, partial shared pages, a one-token question, cancellation before and after staging, a peer closing, and successful retry after a partly reserved batch exhausted the shared page pool. The opt-in hardware JUnit test ran against the real GGUF. [Projection trace](analysis/selected-projection.csv) · [Boundary quality](runs/boundary/quality.csv)

Across warmups and timed executions, 12,768/12,768 first and continuing readouts passed the ordinary-session quality gates. The scored ledger contains 288 distinct full-vector comparisons. The reference and candidate contain different numbers of rows in the ordinary and packed reduction kernels. Bit-identical results are indicated individually. The first hardware command start was attributed for 224 measured request admissions in the primary process; the fresh confirmation deliberately used the stock native library. [Full-vector scores](analysis/full-vector-scores.csv) · [All output hashes](analysis/readouts.csv) · [GPU start and delivery](analysis/gpu-start.csv)

## Shared decode and independent delivery

The archived Step 23 group used serial private ingestion and its four-user shared-prefix decoder for all 24 positions. It completed a co-arriving burst in 3,694 ms on average. The new individually delivered packed-ingestion route used the ordinary per-session decoder and took 5,413 and 5,269 ms across the two JVMs. The archived kernel is a separate-process descriptive control. The next serving experiment should batch compatible, ready decode steps after preserving the first user’s independent first delivery. Compare it against the present package and the shared group on complete client responses.

## Recommendation

On co-arriving groups of four, zero-deadline packed processing took 0.932× and 0.924× of the independent group completion time across the two JVMs. The earliest user’s mean first-response time was 3.604× and 3.560× independent. For sparse arrivals a 150 ms deadline gave the earliest user 1.187× and 1.208× the independent latency. Keep the opt-in admission decision in the caller. Choose a service deadline against the deployment’s independently measured first-user and aggregate objectives. These 24-position bursts provide no broad tail-latency guarantee.

## First-arriving user experiment

The trigger was fixed before serving hardware measurements. It required at least 5% lower mean group completion time and at least 100 ms worse median earliest-client latency on the same four-user trace in both JVMs. [Trigger and trace-by-trace evidence](hybrid/decision.json)

Both criteria were met. In a fresh process, six rotating blocks per scenario compared immediate independent requests, fully packed processing and a harness policy that serves the first client immediately then packs the ready backlog.

| Trace | Schedule | First arrival median (ms) | Last arrival median (ms) | Completed group mean (ms) |
|---|---|---:|---:|---:|
| burst4 | independent | 573 | 2586 | 5609 |
| burst4 | packed0 | 2040 | 2128 | 5227 |
| burst4 | early0 | 564 | 2352 | 5369 |
| stagger4 | independent | 544 | 2366 | 5580 |
| stagger4 | packed150 | 2068 | 2004 | 5331 |
| stagger4 | early150 | 562 | 2178 | 5639 |

On burst4, serving the earliest client immediately saved it 1486 ms at the median versus packing everyone, with 6/6 paired wins. The hybrid’s mean group saving versus independent was 239 ms (5/6). Its mean group saving versus fully packed was -143 ms (4/6). Negative savings indicate an increased group completion time.

On stagger4, serving the earliest client immediately saved it 1488 ms at the median versus packing everyone, with 6/6 paired wins. The hybrid’s mean group saving versus independent was -59 ms (3/6). Its mean group saving versus fully packed was -308 ms (0/6). Negative savings indicate an increased group completion time.

All 192/192 distinct full-vector comparisons passed the numerical gates across 3,744 captured outputs. This is a harness admission policy. [Per-block comparisons](hybrid/paired.csv)
