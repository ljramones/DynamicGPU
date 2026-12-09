# Step 24 · Independently delivered requests and LoomPythia on the M4 Max

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

**Keep immediate service as the default. Ship request packing as a caller-controlled option. Keep Loom as a research adapter with separate full-prefix and incremental numerical expectations.**

On simultaneous four-user arrivals, packing all ready requests saved 416 ms on average over four 24-token responses and won all eight paired blocks. The first user paid 1.47 s on average. A separate six-pair experiment served that user immediately and packed the other three. Its median first delivery was 564 ms, compared with 573 ms for immediate independent service and 2,040 ms for packing all four. Its group finished in 5.369 s against 5.609 s independently, a mean saving of 239 ms with five wins. With staggered arrivals the same policy added 59 ms and won three of six. The branch exposes admission and delivery choices to the caller. These data support selective packing of a ready backlog and leave a universal waiting deadline unjustified.

All 16,512 mapped serving readouts and the 56 separate precision-boundary and lifecycle comparisons met their numerical gates. Of the 56 boundary vectors, 26 matched ordinary whole-question prefill bit for bit. All 56 agreed on their top token. The largest logit change was 0.0161 and the largest KL divergence was 0.00000203 nats. The collective 512-row case used packed weights for independently short questions. The 513-row case split at request boundaries. The 96 ordinary control vectors reproduced the previous implementation exactly. An application with a bit-for-bit golden oracle can use the individual prefill API.

Loom’s generated answers completed both variants across all four wordings and orders for 14/56 original source pairs. Both similarly sized control checkpoints scored 0/56 by that measure. On independently authored two-passage prose, Loom completed 8/32, ordinary Pythia 0/32, and mHC 1/32. The relative advantage replicated, while 24 of the 32 new pairs still lacked a correct answer on at least one side. These quality results came from the released checkpoints. The scope of the Java result is implementation parity and reference performance.

The Java reference matched all 22 schedule-matched CPU vectors and all 17 schedule-matched MPS vectors bit for bit against the authors’ model on the same device. Each vector contains 50,304 FP32 scores. All 14 first-layer arrays passed. The original comparison gate passed 98/101 full vectors, with top-token agreement on 101/101. The three misses compare different CPU execution schedules. The original CPU model reproduces the same differences. At the final position the cached and one-shot schedules differed by 0.1382 maximum absolute logit difference against the frozen 0.10 CPU limit. An explicit full-prefix replay on MPS reproduced all six selected outputs bit for bit and took 1.742 s in the qualification run. Tests requiring exact reproducibility should pin the device, precision and chunking.

The quiet MPS comparison puts the architecture cost in perspective. At 128 occupied tokens Java Loom reached 8.60 tok/s, the authors’ Loom 8.54, and ordinary Pythia 33.36. At 2,040 the rates were 8.10, 7.36 and 24.96. Both Loom implementations use the ATen backend. The measured gap to ordinary Pythia and the separate layer trace point to the matrix-state shift and four reads as the first place to profile in an accelerator implementation. At 2,040 positions, the authors’ last-row matrix views kept 637.5 MiB of storage alive at first logits for 0.3125 MiB of logical data. The Java reference copies those rows into compact cache entries.

## NNJava private requests

Four sessions fork a resident 32,768-token prefix of Llama 3.1 8B Instruct Q4_K_M on the 40-core M4 Max. Each produces 24 full-vocabulary outputs. Independent client threads timestamp actual receipt. Every arm sees the same question IDs, teacher-forced continuation, sampling work and readback. The paired comparison rotates execution order and repeats in a fresh process. The field-register questions range from 18 to 72 tokens. Each policy was timed in eight paired blocks.

| Arrivals | Policy | User first token p50 / p95 (ms) | First user, mean ms saved¹ | Whole group, mean ms saved¹ | Group wins¹ | Later token interval p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| burst2 | Serial, group release | 1079 / 1418 | -573 | -42 | 3/8 | 77 |
| burst2 | Independent | 781 / 1161 | — | — | — | 86 |
| burst2 | Pack ready requests | 785 / 1006 | -285 | 48 | 5/8 | 84 |
| burst4 | Serial, group release | 2511 / 2803 | -1996 | -111 | 2/8 | 211 |
| burst4 | Independent | 1442 / 2580 | — | — | — | 227 |
| burst4 | Pack ready requests | 2094 / 2279 | -1473 | 416 | 8/8 | 192 |
| single | Independent | 489 / 583 | — | — | — | 39 |
| single | Pack ready requests | 484 / 563 | 3 | -2 | 2/8 | 39 |
| sparse4 | Serial, group release | 2247 / 3752 | -3255 | -1155 | 0/8 | 229 |
| sparse4 | Independent | 584 / 1070 | — | — | — | 138 |
| sparse4 | Pack ready requests | 583 / 1043 | -18 | 142 | 4/8 | 119 |
| sparse4 | Pack, wait up to 150 ms | 704 / 1235 | -97 | 75 | 5/8 | 100 |
| stagger4 | Serial, group release | 2462 / 2677 | -1972 | -24 | 5/8 | 205 |
| stagger4 | Independent | 1366 / 2616 | — | — | — | 233 |
| stagger4 | Pack ready requests | 2118 / 2428 | 19 | 202 | 6/8 | 216 |
| stagger4 | Pack, wait up to 150 ms | 2058 / 2157 | -1473 | 460 | 7/8 | 206 |
| stagger4 | Pack, wait up to 50 ms | 1362 / 2253 | -258 | 367 | 8/8 | 216 |

¹ Each saving uses the immediate, independently delivered request in the same process, trace and block as its control. A negative saving means the customer waited longer. Client first-token percentiles pool the users for that trace. The first-user column keeps the earliest arrival distinct. For simultaneous arrivals this is the first user serviced under the frozen ordering. Each percentile describes this replay.

The research control from Step 23 separately times the old shared decoder with group release. The new API keeps one owner thread, independent session state and full output arrays per client. Group latency uses the interval from earliest arrival until the last client receives its 24th token. [Per-client events, GPU timing, lifecycle checks and implementation](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/serving/findings.md) · [Independent block-by-block timing calculation](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/audit/serving-trials.csv)

For four simultaneous users generating 24 positions each, the historical shared-prefix decoder finished in 3.694 s in its own JVM. The new policy that packs every ready question and delivers the continuing tokens individually took 5.413 and 5.269 s in the two timing JVMs. Independent service took 5.809 and 5.705 s. The historical timing includes a different decode algorithm and the group-release contract. A future serving trial can coalesce ready decode calls while preserving each client’s independent delivery time.

In the opt-in API, the owner thread forks a committed session, calls `Session.question(ids)` for each request, passes the ready handles to `LlamaModel.ingestQuestions(...)`, and calls `finish()` to obtain each caller’s vocabulary scores. Closing a pending handle cancels that branch’s tentative writes. Precision on a fork applies to appended tokens. The shared prefix carries the numerical history of its parent. [NNJava code and revision history](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/code/revision.json)

## LoomPythia answers from released checkpoints

The supplied 448 questions are four renderings of 56 counterfactual pairs. A source pair passes the robustness measure below only when **both** answers are right under **all four** renderings. The new prose cases were frozen before model outputs. They use two passages about workshop assignments and metal deliveries, or guest seating and food. In each pair a swap in one passage changes the gold answer while the words, other passage and question stay fixed. Each new pair has one rendering.

| Checkpoint | Source family | Source pairs | Both correct across renderings, best of four | Unrestricted first token | Asserted answer within eight tokens |
|---|---|---:|---:|---:|---:|
| loom | kitchen | 16 | 7 | 0 | 3 |
| loom | locker | 32 | 18 | 0 | 3 |
| loom | museum | 24 | 10 | 0 | 11 |
| loom | workshop | 16 | 4 | 0 | 5 |
| pythia | kitchen | 16 | 1 | 0 | 0 |
| pythia | locker | 32 | 0 | 0 | 0 |
| pythia | museum | 24 | 0 | 0 | 0 |
| pythia | workshop | 16 | 0 | 0 | 0 |
| mhc | kitchen | 16 | 3 | 0 | 1 |
| mhc | locker | 32 | 0 | 0 | 0 |
| mhc | museum | 24 | 1 | 0 | 0 |
| mhc | workshop | 16 | 1 | 0 | 0 |

The unrestricted column requires the exact gold token ID, including leading space and case. On the explicit locker questions Loom scored zero complete pairs by that rule. Matching the first surface word case-insensitively recovered 16/32 or 21/32 depending on fact order. Museum answers often began with “The,” so the rest of the continuation was needed. Two independent blind reviews agreed on all 103 ambiguous fragments, representing 530 responses.

On the 27 original locker questions where Loom first said “incorrect,” its next eight tokens asserted the correct color on 2/27. With the same facts in the same order and an explicit question, it asserted the correct color on 19/27. These item-level counts describe the original 27 misses. [All 27 side-by-side answers](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/audit/loom-incorrect-followup.csv)

Each checkpoint ran on the same tokenized cases. Three metrics capture different behaviors. The first ranks four candidate logits. The second requires the correct next token across the full vocabulary. The third scores an affirmative short answer under the frozen rubric, with ambiguous fragments reviewed blind to model and gold. Results for each cue and order, all greedy continuations, and the 112 verbatim controls per model are archived. [Model and prompt results](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/quality/findings.md) · [Independent pair counts for each rendering](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/audit/quality-cell-scores.csv) · [Independently authored prose fixture](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/campaign/prose/probe.jsonl)

## Java reference adapter

The archived adapter is identical to `tools/research/loom` on NNJava’s `research/loom-step24` branch (Git tree `b3ba30e2cca26c9b688ace80b8595e7f1c63159a`). [Source and build instructions in the archive](https://github.com/ljramones/DynamisGPU/tree/evidence-1.15/docs/evidence/benchmarks-1.15-step24/loomport/source)

The standalone JDK 25 adapter loads the released 2.8B BF16 checkpoint through NNJava’s existing safetensors reader. Java owns the model graph, layer matrix state, strict-causal attention schedule and session forks. CPU and Apple MPS tensor operations run through ATen using a JNI binding. The regular Maven runtime retains its own inference implementation. The comparisons below use full 50,304-element vocabulary vectors and the same 2,048 token IDs.

| MPS path | Occupied prompt | First logits (ms) | Advancing decode (ms/token) | tok/s |
|---|---:|---:|---:|---:|
| pythia | 128 | 80.4 | 29.98 | 33.36 |
| pythia | 2040 | 1299.0 | 40.07 | 24.96 |
| loom | 128 | 167.7 | 117.14 | 8.54 |
| loom | 2040 | 1862.2 | 135.89 | 7.36 |
| java | 128 | 182.1 | 116.27 | 8.60 |
| java | 2040 | 1843.2 | 123.52 | 8.10 |

The checkpoint supports 2,048 positions. The final eight advancing calls in the long timing run start at 2,040. The timing is for this reference implementation, including complete output readback. A CPU-only Maven verification overlapped a few seconds of the first timing attempt. The table uses a complete quiet repeat. The port’s exact previous-position matrices have a logical size of 320 KiB per sequence. Full-length K/V payload adds 720 MiB. Workspace and allocator measurements are recorded separately. [Numerical gates, timing controls, peak storage and per-layer diagnostics](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/loomport/findings.md) · [Independent full-vocabulary recomputation at the six long-prefix anchors](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/audit/loom-full-logit-check.csv)

## Reproducibility

The component packets preserve the failed and retried attempts, frozen inputs, measured outputs, and source hashes. The incremental NNJava Git bundle applies on top of the Step 18 native Metal adapter. All hardware trials used the same advisory lock. [Source bundle](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/code/NNJava-step24.bundle) · [Code revisions](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/code/revision.json) · [Lock receipt](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/campaign/lock.json) · [Machine and base revisions](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/campaign/environment.json) · [Original commission](https://github.com/ljramones/DynamisGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step24/campaign/astra-review.md)
