# DynamisGPU 1.15 Step 8 — short-prompt Q6K and ordinary Metal decode

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

The two experiments use different workloads. The Q6K selector serves products with 14–16 activation rows. The Metal host experiment follows one token through a synthetic 32-layer Q4K stack at a fixed 4K context. The host experiment reuses one physical layer's weights. Its output is a hidden state, and the run includes neither a vocabulary projection nor token sampling.

## Q6K selection in the public API

At Step 7, public AUTO switched to TILED above 1,024 output columns for every Q6K product with 14–16 rows. Narrow products give TILED few column tiles to execute. Increasing the batch lets TILED schedule more work and changes where it becomes competitive.

On the measured M4 Max, the new selector extends the SKINNY region for FP16 input with FP16 output and BF16 input with FP32 output. It applies to inner dimensions 4,096 through 8,192. We measured the endpoints and interpolated between them. The limits are model-specific. Metal and MoltenVK share the same physical 40-core GPU in this run. The adapter-name match also covers the unmeasured 32-core M4 Max. Supported strides and epilogues all receive the selection. Timing evidence covers contiguous matrices with the identity epilogue.

| Number of activation matrices sharing the weights | Largest output width routed to SKINNY at 14–16 rows |
|---:|---:|
| 1 | 3,200 |
| 2 | 1,600 |
| 4 and other batch counts | 1,024 (existing policy) |

The initial candidate in `bc35b03` also extended batch four to 1,152 columns. It changed 24 of the 79 calibration choices on each backend. Every changed choice beat the previous algorithm by the declared paired wall-time rule of at least 5% and 10 wins in 12 rounds. The count is in-sample. The independent validation table below determines acceptance. A conservative cutoff leaves several faster SKINNY cases at larger widths. For example, Metal at 16 rows, batch two and K=4,096 favored TILED at N=2,048, SKINNY at 2,560, and TILED again at 3,072.

In the 84-case validation grid (83 fresh shapes and one published Step 7 control), public AUTO changed 19 choices per backend. All 12 changed batch-one and all four changed batch-two choices met the win rule on both backends. At batch four the same two choices were inconclusive and one was a reproducible loss on each backend. At 16 × 1,025 × 4,096, FP16 to FP16 and batch four, switching to SKINNY cost about 15%. We retired the four-batch extension and froze `4881787` before running a third grid. This drops an entire batch category without adding a special case for the width that failed.

At the previously reported BF16 regression shape with the same dimensions and batch one, the old route's forced TILED arm and actual patched AUTO took 708.8 and 154.5 µs on Metal, and 510.0 and 178.6 µs on MoltenVK. At 14 rows and 1,025 columns, a fresh shape, the paired savings were 611 and 355 µs respectively. Those are per-product timings with repeated dispatches per submission. They apply to short prompts.

### Independent confirmation of the narrower rule

The third grid contained 24 fresh shape/type tuples and one labeled repeat of the batch-four regression. The final candidate changed 14 of these 25 choices on each backend. The previous default in these changed cases was TILED. All timings below compare actual public AUTO with its old route's forced arm in the same counterbalanced rounds.

| Final candidate, 25 cases per backend | Metal | MoltenVK |
|---|---:|---:|
| Changed picks meeting the 5% and 10/12 win rule | 14/14 | 13/14 |
| Changed picks inconclusive / losses | 0 / 0 | 1 / 0 |
| Median per-case wall saving across changed picks | 168.5 µs | 199.9 µs |
| Range of per-product wall savings | 29.9–920.3 µs | 26.4–446.9 µs |
| Worst AUTO / fastest forced wall time among changed picks | 1.007× | 1.006× |
| Cases over 1.15× across the full grid, old → new | 18 → 5 | 16 → 4 |

The inconclusive MoltenVK call was 16 × 3,199 × 4,096, batch one, FP16 to FP16. AUTO took 0.957× the previous route's time. At the repeated losing batch-four shape the final AUTO chose TILED again, measuring within 0.4% of forced TILED on each backend.

**What is still open.** Every remaining >1.15× miss on the confirmation grid already used the same algorithm under the old policy. The worst current ratio is 2.64× on Metal at 16 × 1,151 × 8,192, BF16 to FP32 and batch four, and 1.32× on MoltenVK at 15 × 1,601 × 8,192, FP16 to FP16 and batch two. The changed region qualifies for the branch. The full-grid 1.15× target remains open. A later batch-four investigation should distinguish the precision pairs and test them at the same shapes. Both input and output types vary together in the current evidence.

**Precision.** SKINNY and TILED reconstruct the same Q6K weights. They add partial sums in different fixed orders. A newly routed AUTO call can therefore return different low bits. Both algorithms retain the existing contract, with bit-exact CPU references for the identity epilogue measured here. Forced selection pins the order, and reproducible AUTO selects TILED. Tests compare all AUTO output bytes with its selected algorithm and compare three complete output rows of every batch with each forced algorithm's CPU reference. The public overload `algorithm(shape, weights)` reports the actual choice.

## Ordinary single-token decode

The archived first-ten-minute windows reproduced the prior diagnosis. Mean latency grew by 2.599 ms from Step 6 to Step 7, and measured GPU time grew by 2.530 ms, accounting for 97.4% of the change. Step 7's paired wall-minus-GPU-minus-encoding time was 1.667 ms at the median. No counter in those ordinary logs split that residual into submission and completion.

The first Step 8 experiment exposed an API constraint before it recorded a token. Every layer applies RoPE to the query and key. Each call uses `checkErrors` to catch invalid positions. That makes 64 single-use error readbacks per token. `GpuCommandEncoder.record()` rejects a command list containing even one. This matters for an NNJava caller considering a direct move from fresh recording to replay. The failed attempt is archived.

The corrected experiment used four arms in a balanced order. Two used the ordinary checked public path, one with only start and finish clocks, one with encoder creation, recording, submit and completion clocks. For the other two, a test encoder copied each RoPE error report to its own slot in one mappable allocation. Fresh encoding and replay used the same status copies, GPU work, submission and wait. Every token also mapped and parsed all 64 reports inside its wall timer. Fault injection first set an invalid RoPE position, checked the error code, first index and count in every slot on both arms, then restored the valid position and checked that every slot cleared.

Replay captures the 8,192-byte upload and 448 dispatches once. On native Metal, a replay still creates a new command buffer and stages the upload. The bridge encodes the pipeline, buffer bindings, parameters and dispatches again before commit. Executing 64 status resets and 64 status transfers also introduces blit boundaries among compute dispatches. GPU time overlaps the host's submit and wait spans. The ordinary timer ends when the wait returns, including its error handling. The mapped paths include the subsequent host check. The step measures synchronous fixed-position decode. A model runner would also have to update the token and KV position between submissions.

### Ten-minute results

There were 379 prefill/decode cycles, 12,128 completed decode tokens and 3,032 four-arm comparisons in 600.65 seconds. Before and after the load all four arms produced the same 4,096 FP16 values bit for bit. Times below are per token in milliseconds. Throughput uses token count divided by total timed wall duration for each arm, excluding the intervening prefill work.

| Arm | Wall p50 / p99 | GPU p50 / p99 | Submit p50 / p99 | Decode tok/s |
|---|---:|---:|---:|---:|
| Ordinary fresh, timing control | 21.873 / 26.993 | 19.832 / 24.829 | — | 45.04 |
| Ordinary fresh, phase clocks | 21.862 / 26.705 | 19.792 / 24.616 | 1.073 / 1.590 | 45.02 |
| Mapped checks, freshly encoded | 21.773 / 26.246 | 19.750 / 24.188 | 1.042 / 1.537 | 45.24 |
| Mapped checks, replayed | 20.975 / 25.467 | 19.748 / 24.240 | 1.027 / 1.538 | 47.00 |

**Where the ordinary time goes.** On the traced arm, encoder creation took 0.00075 ms at the median, recording 0.474 ms and the submit call 1.073 ms. The completion wait took 20.277 ms, including GPU execution. Calculating differences on each token gave 2.117 ms for wall minus GPU and 1.645 ms after also deducting encoding. The median of wait minus the entire GPU duration was 0.557 ms. The API exposes GPU duration but no aligned start/end timestamps, so that last quantity cannot isolate a scheduling or wakeup delay. Adding the host phase clocks cost 0.0015 ms in paired median wall time (0.0134 ms in the mean). The measured p99 end-to-end times are in the table.

**What replay buys.** Against freshly encoded work with the same mapped checks, replay saved a paired median **0.824 ms/token** (mean 0.829), winning 2,769/3,032 comparisons. The paired wall-minus-GPU saving was 0.815 ms, and the paired median GPU difference was 0.049 ms. Only 0.018 ms of paired median saving occurred inside `submit()`. The measured difference between the arms' wall p99 values was 0.779 ms. Complete-minute paired median wall savings ranged from 0.714 to 0.952 ms. Recording once cost 4.554 ms in this run. That cost is recovered in approximately six identical token submissions at the measured mean saving, assuming the graph and its inputs can be reused as measured.

**Separating the two changes.** Changing ordinary fresh error handling to mapped fresh handling saved 0.086 ms in paired median wall time. Switching from ordinary traced fresh to mapped replay saved 0.910 ms overall. Comparing the two mapped arms isolates reuse and yields the 0.824 ms figure. The measured GPU medians differed by 0.0025 ms. No per-dispatch profiler or JVM pause instrumentation was active.

**Next host experiment.** Measure the time to stage the upload, encode all 448 dispatches and their bindings, and commit the native command buffer. Use aggregate clocks around those three operations and retain the ordinary timing control. Replay still spends about one millisecond in submission. Changes to the native bridge or the public checked-replay API can then be judged by end-to-end token latency with injected-fault checks and identical outputs. An NNJava implementation additionally needs to supply changing token input and KV position and preserve per-submission error delivery.

## Conformance and evidence

The final source revision passed all five conformance profiles. Counts below aggregate the named Surefire classes in each invocation. The profiles skip hardware or opt-in benchmarks that are outside their configuration.

| Profile | Executed | Skipped | Failures / errors |
|---|---:|---:|---:|
| Portable clean verify | 292 | 285 | 0 / 0 |
| Native Metal | 410 | 167 | 0 / 0 |
| MoltenVK | 413 | 164 | 0 / 0 |
| Metal/Vulkan cross-backend | 4 | 0 | 0 / 0 |
| lavapipe | 168 | 19 | 0 / 0 |

The 12 completed queue stages and the first rejected host attempt are archived with their commands, source revisions and exit status. All hardware jobs ran one at a time. All 13 scored CSVs can be regenerated from the archived records. The machine was on AC in Automatic power mode.

## Earlier decisions that still apply

- At 33 tokens, the exact-weight three-by-eleven Q4K K/V split saved 5.6% on Metal and 8.1% on MoltenVK over the public stack. The other projections and the caller's weight-reconstruction policy matter to that comparison.
- On MoltenVK, the 15/16-token route that keeps K/V on SKINNY and allows FP16 weight reconstruction for the other projections saved 12.3% and 20.1% in the Step 7 second-seed check.
- Retain the dense FP16 selector candidate for further qualification around transposed-B batch two and five-row ordinary-B products. The Step 7 down-projection shuffle saved 1.3% and won 8/12 on Metal, below the adoption gate.
- For NNJava versus llama.cpp, compare teacher-forced logits on identical checkpoints and tokens, then time decode at matched context depths. The fixed-position stack tests the Java GPU entry point without those model dependencies.

[Step 7 report](benchmarks-1.15-step7.md) · [Step 8 evidence and reproduction instructions](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step8/README.md)
