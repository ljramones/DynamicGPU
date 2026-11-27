# DynamisGPU 1.15 Step 9 — where Metal decode time goes

The local `perf/1.15` branch fast-forwarded from `44e554c` to `0d7c7f5`. Its only production change in that range is the narrowed Q6K selector. Step 9 measures the merged code on a 40-core M4 Max. The replay and status-reuse experiments are test fixtures on the separate Step 9 branch.

**Decision.** Keep the narrowed Q6K selector and the ordinary RoPE resource handling. Reusing all 64 error buffers saved 0.019 ms per token. Checked replay remains experimental. It saved 0.826 ms at fixed 4K and 0.630 ms with changing inputs across a KV page boundary, against fresh encoding with identical mapped checks. The KV copy-on-write leak has a separate correction.

## Rechecking the Step 8 diagnosis

Reconstruction from all 3,032 matched Step 8 pairs gives a mean wall saving of **0.8291 ms/token** for fixed-position replay. Of that, 0.4969 ms came before submission, 0.0170 ms inside submission, 0.3167 ms between submit return and completion, and −0.0015 ms in the final check. Replay had lower mean wall time in all 379 cycles. The overlapping GPU time fell by 0.0621 ms. At the Step 8 replay arm's 20.040 ms mean GPU time and 21.275 ms mean wall time, a synchronous caller eliminating the entire remaining wall-minus-GPU interval could reach 49.90 tok/s, from 47.00. This ceiling assumes the same GPU workload and duration.

## Fixed-position attribution

The 32-layer Q4K fixture interleaves four implementations on the same input and fixed 4K history. Each implementation runs both with internal clocks enabled and disabled. It submits exactly one 8,192-byte input upload and 448 dispatches per token. One 512-token prefill separates each set of 32 measured decode tokens. The caller interval covers creation, encoding, submission, wait, error delivery, the GPU-time query and handle closure. Complete-group paired arithmetic means provide the reported phase breakdown. GPU duration is overlapping.

- **Ordinary checked fresh** uses the public RoPE implementation, which allocates one status resource per rotation and checks it through the submission. There are two rotations per layer.
- **Checked fresh with retained slots** uses the same RoPE implementation and the same checked submission. A test device view hands each rotation a slice of its dedicated retained error buffer. The experiment awaits completion before reusing the 64 slots.
- **Mapped fresh and mapped replay** each issue 64 resets and 64 status copies and inspect all 64 slots after their wait. This is the matched replay comparison. Mapped replay captures the same fixed upload and dispatch graph once.

The instrumented worktree was built from harness `0b498f3` with the archived patch applied. The stock native bridge and ordinary Metal command queue supply GPU time. An internal timer at the command, wait or cleanup boundary is a host elapsed interval. Blocking native wait includes GPU execution. Releasing a RoPE status normally returns a suballocation to a pool. The logical release count does not count physical Metal buffer deallocations. The clocks-off observations still run on the diagnostic build and include its disabled hook checks. [Timing definitions](evidence/benchmarks-1.15-step9/instrumentation/README.md)

### What the ordinary caller gained

The ten-minute mixed workload completed **366 cycles, 11,712 timed decode tokens and 1,464 matched groups**. Each group contained all four implementations with clocks on and off. All four produced identical 4,096-value FP16 outputs before and after the run. Each delivered a deliberately invalid RoPE position and cleared it on the following valid call.

| Implementation, inner clocks off | Mean wall ms/token | Mean GPU ms/token | p99 wall ms | Tokens/s |
|---|---:|---:|---:|---:|
| Ordinary checked fresh | 23.038 | 20.850 | 30.401 | 43.41 |
| Checked fresh, reusable error slots | 23.018 | 20.893 | 30.807 | 43.44 |
| Mapped fresh | 23.029 | 20.854 | 30.956 | 43.42 |
| Mapped replay | 22.203 | 20.871 | 30.018 | 45.04 |

Reusing the 64 status resources saved **0.019 ms/token (0.08%)** and won 747 of 1,464 comparisons. Its mean saving was 0.059 ms in the first half and −0.020 ms in the second. Keep the ordinary RoPE error-buffer implementation. Matched replay saved **0.826 ms/token**, increased throughput **3.72%**, and won 355 of 366 cycles. The difference was 0.822 ms in the first half and 0.829 in the second. Absolute throughput differs from Step 8. Use within-run pairs to evaluate each change. [Per-arm distributions](evidence/benchmarks-1.15-step9/results/fixed-arms.csv) · [Paired means and quantiles](evidence/benchmarks-1.15-step9/results/fixed-paired.csv)

### Where the wait difference came from

With inner clocks enabled, the fresh-minus-replay mean wall difference was **0.853 ms/token**. Creating and recording the encoder accounted for 0.518 ms, submit for 0.008 ms, and submit return through completion for **0.328 ms**. The mapped check cost replay about 0.001 ms extra. The following rows show the nesting within the wait.

| Instrumented scope | Fresh minus replay, ms/token | Scope relationship |
|---|---:|---|
| Blocking native wait | 0.2791 | About 85% of the wait difference |
| Completion polling | 0.0485 | Includes the callback below |
| Resource-retirement callback | 0.0477 | Part of completion polling |
| Final releases of the 64 temporary RoPE resources | 0.0180 | Part of that callback |

The mean GPU-duration difference in those pairs was 0.0032 ms. The blocking timer spans a native semaphore wait and cannot separate command scheduling, GPU completion notification and host wakeup. The buffer-reuse intervention measures what an ordinary caller could recover. It supports closing this optimization. [Exact time partition](evidence/benchmarks-1.15-step9/results/fixed-partition.csv) · [Instrumentation definitions](evidence/benchmarks-1.15-step9/instrumentation/README.md)

### What submit does

An instrumented ordinary submission averaged **1.176 ms**. Encoding 448 dispatches took **0.816 ms** (69%), encoding other transfers took **0.297 ms** (25%), staging the 8 KiB input upload took 0.0017 ms, and native commit took 0.0077 ms. There were 2,528 buffer bindings and 4,451 Java-to-native calls inside submit. These counts identify where to examine batching if NNJava's trace warrants it. The entire submit interval is an upper bound on savings from eliminating that work. [Counts](evidence/benchmarks-1.15-step9/results/fixed-counts.csv)

## Changing inputs and crossing a KV page

The stock Metal runtime ran 12 counterbalanced rounds, with eight successive positions 4,030–4,037 per arm. Each arm had its own fork of the same starting KV history. Moving replay created one recording on the first token, updated 96 parameter blocks on later tokens and rebound 96 page-table slots when it crossed the 64-token page boundary at position 4,032. The timing includes input staging, KV reserve, parameter and binding updates, graph creation on first use, submit, wait and fault checks. Each trajectory advanced real KV state. Validation checked all 8,192 hidden-state bytes and 131,072 newly written KV bytes at each position across all 32 layers. Replays and fresh calls agreed. An injected fault in the K rotation of layer eight was delivered on all three paths, followed by a successful same-position retry. The ordinary path reports a submission error. The experimental mapped caller inspects its slots after a successful wait.

| Whole eight-token trajectory, 96 tokens per arm | Mean wall ms/token | Tokens/s |
|---|---:|---:|
| Ordinary checked fresh | 18.980 | 52.69 |
| Matched mapped fresh | 18.859 | 53.03 |
| Mapped replay | 18.229 | 54.86 |

Against matched mapped fresh, replay saved **0.630 ms/token**, including first use. The first replayed token cost 0.217 ms extra on average, followed by a 0.751 ms mean saving across the other seven. At the page crossing, parameter, binding and input updates averaged 0.210 ms, and replay still saved 0.671 ms. Including trajectory fork/buffer setup and recording close, replay saved **5.05 ms per eight tokens** against mapped fresh (11/12 rounds) and **6.03 ms** against ordinary checked fresh (10/12). The validation downloads, shared model/history setup and final teardown of the remaining fixture buffers are outside those comparisons. This short test uses a fixed attention split and dispatch graph. A new graph shape, an in-flight mutation, or a submit-level error contract needs separate qualification before exposing a public checked-replay facility. [Moving phase distributions](evidence/benchmarks-1.15-step9/results/moving-arms.csv) · [Per-position comparisons](evidence/benchmarks-1.15-step9/results/moving-paired.csv) · [Setup-inclusive trajectories](evidence/benchmarks-1.15-step9/results/moving-trajectory-paired.csv)

## KV-cache lifetime finding

During the moving-fixture setup we traced a retained allocation to `PagedKvCache.reserve`. Copying a shared, partially filled page left four temporary buffer views open per layer. Those views could hold the K and V pools after the cache closed while the device stayed open. A two-layer regression filled four distinct pages, closed the cache before submit, verified all 512 copied bytes after execution and counted pool release. On the parent version, zero of four pools were released while the device remained open. Closing each temporary view after recording the copies released all four while preserving every copied word. This affects fork/copy-on-write users. It ran outside the timed decode loop.

Production fix `1be961f` and its separate native regression `f379e1e` are on local `perf/1.15-kv-cow-lifetime`. The measured Step 9 runtime used its original production source throughout. [Fix, regression and evidence](evidence/benchmarks-1.15-step9/lifetime/README.md)

## Q6K follow-up on the merged rule

All 40 shapes per backend passed AUTO/forced output parity and algorithm-specific CPU checks, including fused residual addition. The two practical findings are that input type can move the batch-four decision and that the current cutoffs remain conservative at K=6,144.

| Batch four, M=16, K=8,192, N=1,151 | Metal SKINNY / TILED (µs per product) | MoltenVK SKINNY / TILED (µs per product) |
|---|---:|---:|
| FP16 input, FP16 output | 1,185 / 1,448 | 1,427 / 1,639 |
| FP16 input, FP32 output | 1,179 / 1,450 | 1,431 / 1,640 |
| BF16 input, FP16 output | 1,250 / 3,304 | 1,429 / 1,821 |
| BF16 input, FP32 output | 1,249 / 3,305 | 1,430 / 1,817 |

On Metal, changing FP16 input to BF16 roughly doubled TILED time at this shape. The output type had little effect. At N=1,025 and K=4,096, the same batch-four comparison reversed for FP16 input: SKINNY took about 1.13× TILED time on Metal and 1.15–1.17× on MoltenVK. BF16 input at that width favored SKINNY on Metal and was close on MoltenVK. This rules out a single width extension for both precisions and both backends.

At K=6,144, SKINNY beat TILED on all 16 intermediate-K cases per backend. That held on both sides of 1,600 columns at batch two and 3,200 at batch one, with and without residual addition. AUTO still chooses TILED immediately above those cutoffs. These are neighboring tests of the merged rule. Expanding a region would require independent confirmation across a wider range. The 32-core M4 Max and non-contiguous layouts remain unmeasured. [Per-shape Metal results](evidence/benchmarks-1.15-step9/results/metal-q6k.csv) · [MoltenVK results](evidence/benchmarks-1.15-step9/results/vulkan-q6k.csv)

The full-grid target of 1.15× the fastest forced kernel remains open. These 40 shapes intentionally probe decision boundaries. The counts describe this grid rather than the frequency of misses in a model.

| Public AUTO above 1.15× | Intermediate K, 16 cases | Batch four, 24 cases | Worst case across all 40 |
|---|---:|---:|---:|
| Metal | 6 | 16 | 2.65× at batch four, N=1,151, K=8,192, BF16 to FP32 |
| MoltenVK | 6 | 6 | 1.32× at batch two, N=1,601, K=6,144, BF16 to FP32 |

## What to do next

1. Keep the Step 8 Q6K extension on local `perf/1.15`, with its 40-core device qualification. Any further rule should differentiate input precision and be evaluated on a newly frozen grid. The batch-four results above identify a specific BF16 opportunity.
2. Keep moving checked replay in the harness. It preserved the hidden state and the newly written KV slots, and its gain survived charging for graph construction and page rebinding. A production API would also need recording invalidation when attention split count or scratch layout changes, explicit in-flight ownership and compatible fault delivery.
3. Put the next performance effort into GPU execution and a matched NNJava model. In this fixed run, replay averaged 20.871 ms GPU and 22.203 ms wall. Eliminating the remaining wall-minus-GPU interval at unchanged GPU time would lift this particular synchronous workload from 45.04 to **47.91 tok/s**. If a future host trace is warranted, collect native commit, Metal GPU start/end and completion-handler/wakeup timestamps on a common time base and measure the trace overhead. The fixed run already prices submit, final release and bulk status reuse.
4. Review the KV lifetime correction separately for inclusion in the performance branch. Its acceptance criterion is resource retirement and correct copied bytes on a live device.

## Scope for NNJava

These runs use a synthetic stack with one physical layer's weights reused across 32 logical layers and end at the hidden state. The NNJava roadmap still lists its GGUF reader and throughput GPU adapter as pending (IO-04 and EXEC-04). A matched comparison requires the same real checkpoint, token IDs and context depths, with teacher-forced logits checked first. The Step 6 same-machine llama.cpp checkpoint can supply the reference side. [Step 6 reference workload](benchmarks-1.15-step6.md)


## Validation and custody

The stock-runtime source used for moving replay and full conformance was `5325520`. The Q6K grid ran on `ec3d652`; the fixed-position diagnostic overlay ran on `f3f8839`. All jobs used one advisory lock. The freeze file and hardware environment identify the 40-core M4 Max, macOS 27.0.1 and Temurin 25.0.4, on AC power in Automatic mode. Follow the evidence index to reproduce every table from the archived rounds. [Reproduction](evidence/benchmarks-1.15-step9/README.md) · [Stage commands, revisions and test counts](evidence/benchmarks-1.15-step9/raw/manifest.jsonl)

| Step 9 conformance profile | Executed | Profile skips | Failures or errors |
|---|---:|---:|---:|
| Portable | 292 | 285 | 0 |
| Native Metal | 410 | 167 | 0 |
| MoltenVK | 413 | 164 | 0 |
| Cross-backend | 4 | 0 | 0 |
| lavapipe | 168 | 19 | 0 |

On the separate correction, the focused copy-on-write lifetime test executed once each on native Metal, MoltenVK and lavapipe, with zero skips or failures. All four labelled pools retired on the still-open device and the child read back the correct four pages. [Per-device results and commands](evidence/benchmarks-1.15-step9/lifetime/hardware.csv)
