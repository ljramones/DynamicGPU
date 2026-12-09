# Step 17 · What reaches the NNJava caller at an occupied 4K context

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

40-core Apple M4 Max, native Metal, Llama 3.1 8B Instruct Q4_K_M. Measurements use resident weights, 4,096 prefix tokens and 128 advancing single-token decode calls, each returning 128,256 FP32 logits. The prompt, checkpoint and native executable are pinned in each comparison’s provenance ledger.

The machine ledger identifies a MacBook Pro Mac16,5 with 128 GB of unified memory. The run used arm64 macOS 27.0.1 build 26A434 and Temurin OpenJDK 25.0.4+7. AC power settings reported Low Power Mode disabled. These matched warmed windows do not establish hour-long thermal stability.

## Final packaged comparison

Review of recorded-command updates exposed an API compatibility issue in the first integration. General AUTO and forced algorithms have callers that replace one of six bindings, edit parameters or change group counts when replaying a recording. The compact shape-specialized shaders have different physical layouts. The revised API gives NNJava’s fixed-shape path an explicit `QuantizedGemm.createForFixedDispatches(device, input, output)` factory. The ordinary factories continue to expose their existing recording layout. The final experiment compares the revised packages in a single four-arm campaign, after this API change.

The final down-only source is DynamisGPU `45e1bbe`, and the combined source is `d64e37d`. They carry the fixed-dispatch changes from `693a778` and `d98b247` plus the SPIR-V modules needed to report workgroup memory. NNJava commit `2de5ae1` switches its model-owned projection instance to the fixed factory. Both GPU revisions encode minimum required byte lengths per buffer and stop extraneous workgroups before indexing. The specialized shaders check the x, y and z bounds. The final sources, generated Metal, recording tests and exact diffs are available in the accompanying source package.

**Keep complete down as the measured baseline. The incremental K/V path missed the promotion gate on this run.** Complete down raised throughput from 44.74 to 47.37 tok/s (+5.9%), saving 1.241 ms/token, or 158.8 ms per 128-call response. It won 8/8 paired blocks. The combined package reached 47.41 tok/s and saved a further 0.014 ms/token. llama.cpp reached 59.89 tok/s in these same blocks.

| Packaged arm | tok/s | ms/token | Matched native throughput | ms/response | ms/token above 90% target |
| --- | --- | --- | --- | --- | --- |
| Stock | 44.74 | 22.349 | 74.7% | 2860.7 | 3.797 |
| Down only | 47.37 | 21.109 | 79.1% | 2701.9 | 2.556 |
| Down plus K/V | 47.41 | 21.094 | 79.2% | 2700.1 | 2.542 |
| llama.cpp | 59.89 | 16.697 | 100.0% | 2137.2 | — |

90% of this native control is 53.90 tok/s, which gives a budget of 18.552 ms/token. The complete-down package reached 79.1% of native and needs another 2.556 ms/token to meet the target. Latency here includes the 128,256-float vocabulary readback on every advancing step.

Individual 128-call block means ranged as follows. Stock 20.09–29.77 ms/token, Down only 19.25–25.89 ms/token, Down plus K/V 18.57–27.82 ms/token, llama.cpp 12.96–19.83 ms/token. Load history and transient scheduling are possible contributors to the spread. This experiment supplies paired timing controls and does not identify a cause.

| Comparison | Mean ms saved/token | Median | Wins | Process set 1 | Process set 2 | Calls 2–64 | Calls 65–128 | Baseline first | Candidate first | Timing gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Down only vs Stock | 1.241 | 0.857 | 8/8 | 1.599 | 0.882 | 1.318 | 1.163 | 0.570 | 1.911 | PASS |
| Down plus K/V vs Down only | 0.014 | 0.239 | 6/8 | -0.355 | 0.383 | -0.187 | 0.211 | 0.128 | -0.100 | FAIL |
| Down plus K/V vs Stock | 1.255 | 1.292 | 7/8 | 1.244 | 1.265 | 1.131 | 1.374 | 0.698 | 1.812 | PASS |

Four resident engines each execute four blocks per fresh process set. The order reverses in set two, with equal-length warm trajectories before each timed response. Each of the eight paired comparisons uses the same sequence. Per-call, per-block and per-order data are in `evidence/model/final`. The timing rule requires a win in at least seven blocks and a positive mean saving in each process set.

| Engine / full-vocabulary hash equality | Process set 1 | Process set 2 |
| --- | --- | --- |
| Stock | 129/129 | 129/129 |
| Down only | 129/129 | 129/129 |
| Down plus K/V | 129/129 | 129/129 |
| llama.cpp | 129/129 | 129/129 |

An instrumented bridge counted specialized dispatches in separate, untimed processes. Prefix preparation issued zero in all three arms. Both measured decode calls produced the per-token counts below.

| Final packaged route | Q4_K down | Q6_K down | Q4_K K/V | Q6_K K/V |
| --- | --- | --- | --- | --- |
| Stock | 0 | 0 | 0 | 0 |
| Down only | 16 | 16 | 0 | 0 |
| Down plus K/V | 16 | 16 | 48 | 16 |

| Normal public package | NNJava JAR SHA-256 prefix | GPU primitive JAR SHA-256 prefix |
| --- | --- | --- |
| Stock | `25d59ce029994193` | `96831da16680a6e4` |
| Down only | `22b09271d235bf5e` | `96831da16680a6e4` |
| Down plus K/V | `22b09271d235bf5e` | `6b81f203ab23a0b5` |

### Final packaged conformance

| Source configuration | Profile | Result | Exit | Executed | Skipped | Failures / errors | Attempts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Down only | portable | PASS | 0 | 297 | 292 | 0 / 0 | 1 |
| Down only | metal | PASS | 0 | 420 | 169 | 0 / 0 | 1 |
| Down only | moltenvk | PASS | 0 | 420 | 169 | 0 / 0 | 1 |
| Down only | lavapipe | PASS | 0 | 170 | 19 | 0 / 0 | 1 |
| Down only | cross | PASS | 0 | 4 | 0 | 0 / 0 | 1 |
| Down plus K/V | portable | PASS | 0 | 298 | 293 | 0 / 0 | 1 |
| Down plus K/V | metal | PASS | 0 | 422 | 169 | 0 / 0 | 1 |
| Down plus K/V | moltenvk | PASS | 0 | 421 | 170 | 0 / 0 | 1 |
| Down plus K/V | lavapipe | PASS | 0 | 170 | 19 | 0 / 0 | 1 |
| Down plus K/V | cross | PASS | 0 | 4 | 0 | 0 / 0 | 1 |

Both final revisions passed all five conformance profiles. The production-case numerical evidence is strongest at the tested device, formats and shapes. The screen, routing diagnostics and complete checkpoints cover different levels of the calculation.

## Independent three-arm comparisons before replay qualification

| Comparison | Baseline tok/s / ms | Candidate tok/s / ms | llama.cpp tok/s / ms | ms saved/token | Native throughput share | Paired wins | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Packed down | 49.23 / 20.312 | 51.17 / 19.543 | 67.86 / 14.737 | 0.769 | 75.4% | 8/8 | Timing passed |
| Packed K/V | 53.11 / 18.830 | 54.24 / 18.435 | 72.70 / 13.755 | 0.395 | 74.6% | 7/8 | Timing passed |
| 128-key attention splits | 52.68 / 18.981 | 53.55 / 18.676 | 75.47 / 13.250 | 0.305 | 70.9% | 7/8 | Timing passed, qualify rounding |

The down comparison pairs stock NNJava with both specialized down kernels. The K/V comparison starts from packaged complete down and adds the selected K/V kernels in a second packaged primitive. The attention comparison also starts from complete down and changes the split width in an experimental adapter. Each sweep has its own native control. Reported rates divide 1,000 by mean whole-response milliseconds per token. Summing gains across these sweeps would mix loads and baselines.

The matched native control ranged from 67.86 to 75.47 tok/s across these three sweeps. Use the candidate-minus-baseline milliseconds inside each block when comparing optimization effects.

The 128-key split saved 0.305 ms/token in the complete attention trial. Its mean saving was -0.161 ms/token with the baseline first and +0.771 with the candidate first. The direction reversed with timed order. Keep this route experimental even though it cleared the declared timing gate. Changing the split also changed the full-vocabulary bytes, as quantified below.

## Distance to the matched target in the three-arm runs

| Comparison | Target tok/s | Target ms/token | Extra ms/token to save | ms saved per 128 calls | Candidate minus native ms/response |
| --- | --- | --- | --- | --- | --- |
| Packed down | 61.07 | 16.374 | 3.169 | 98.4 | 615.2 |
| Packed K/V | 65.43 | 15.283 | 3.152 | 50.5 | 599.1 |
| 128-key attention splits | 67.92 | 14.722 | 3.953 | 39.1 | 694.4 |

The target is a latency budget for this checkpoint and occupied prefix. It has to be recalculated whenever the native control moves.

## Measurement design

Each sweep starts two fresh sets of three resident processes. Process creation order reverses in the second set. Each set runs four blocks, alternating the two Java arms and placing llama.cpp first or last. Each measurement follows a warmed 128-call continuation and truncates back to the same occupied cache. The timed region includes every synchronous public decode and full vocabulary readback. Hashing runs separately. The performance gate requires at least seven of eight paired wins and positive mean savings in each process set.

All whole-model blocks use the same frozen 4,224 token IDs. The two process sets test order and repeatability on that sequence. The independent input seeds in this report apply to the isolated attention experiment. Each GPU job acquired the same exclusive lock.

| Comparison | Process set | All calls ms saved | First call | Calls 2–64 | Calls 65–128 | Wins |
| --- | --- | --- | --- | --- | --- | --- |
| Packed down | 1 | 0.618 | 0.791 | 0.737 | 0.497 | 4/4 |
| Packed down | 2 | 0.919 | 1.083 | 0.968 | 0.869 | 4/4 |
| Packed K/V | 1 | 0.454 | 0.125 | 0.507 | 0.407 | 3/4 |
| Packed K/V | 2 | 0.336 | 0.323 | 0.275 | 0.395 | 4/4 |
| 128-key attention splits | 1 | 0.203 | 0.424 | 0.459 | -0.051 | 3/4 |
| 128-key attention splits | 2 | 0.407 | 0.604 | 0.493 | 0.319 | 4/4 |

## Kernel eligibility and the first packaged routes

In the earlier packaged comparison, DynamisGPU commit `f86607b` dispatched both down kernels through the public `QuantizedGemm.encode` AUTO path. An adapter discovers its GPU core count from the active Metal device’s IOKit registry ID once. Unknown counts and older compatible bridges use the general path. Dispatch requires native 40-core Apple M4 Max, fixed-width 32-lane shuffles, capacity for the workgroup and binding layout, dense batch-one FP16→FP16, transposed weights, α=1, β=0, and 16-byte aligned vector inputs. The 14,336→4,096 down kernel requires a residual-only epilogue and aligned FP16 residual/output. Each group reads the original packed weights and writes one FP16 result after residual addition in FP32. Explicit algorithms keep their own pipelines and reproducible AUTO selects TILED.

Commit `822b5d0` extends that packaged path to dense 4,096→1,024 Q4_K and Q6_K projections with an empty epilogue on the same device. The role labels describe workload use. Selection uses the qualifying product’s type, shape and epilogue. These kernels add no second weight allocation. NNJava dependency commit `c7b003e` pins the local Step 17 runtime. The K/V comparison swaps the primitive JAR only. The attention split is experimental.

The down-only receipt run verified zero specialized prefix dispatches and the following counts in each of two decode submissions. 16 `qgemm.skinny.q4k.down`, 16 `qgemm.skinny.q6k.down`. These receipts use an instrumented bridge in a separate process.

The K/V receipt run verified zero specialized prefix dispatches and the following counts in each of two decode submissions. 16 `qgemm.skinny.q4k.down`, 16 `qgemm.skinny.q6k.down`, 48 `qgemm.skinny.q4k.kv`, 16 `qgemm.skinny.q6k.kv`. These receipts use an instrumented bridge in a separate process.

The down Metal sources at initial integration `f86607b` reproduce the Step 16 arithmetic after renaming generated symbols and compacting the unused Q4 binding slot. The final fixed kernels additionally reject excess group indices. Both frozen MSL digests and their normalized comparisons are in `experiment/down/metal-parity.json`. A provider compiled against the preceding API loaded with the new JAR and returned zero through the default `GpuAdapter.coreCount()`. The native query is optional on bridge ABI 6.

## Numerical evidence

| Comparison | Stock exact /129 by fork | Candidate exact /129 by fork | Native exact /258 | Precision gate |
| --- | --- | --- | --- | --- |
| Packed down | 129, 129 | 129, 129 | 258 | PASS |
| Packed K/V | 129, 129 | 129, 129 | 258 | PASS |
| 128-key attention splits | 129, 129 | 1, 1 | 258 | PASS |

Each exact check compares all bytes of the FP32 vocabulary at positions 4,095–4,223 against that engine’s frozen output. Byte agreement across repeated runs uses separate per-engine references. For down and K/V the SKINNY lane assignment, FP32 reduction tree, and final FP16 rounding are preserved. The hardware conformance test includes signed scales, a subnormal activation, signed zero, and a residual. The finite fixtures and single token sequence leave exceptional inputs and other models outside the measured evidence.

| Attention fork | Reference | Exact vectors | Top-1 agreements | Max RMS | Max absolute | Max KL (nats) | Failed positions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | nnjava | 1 | 129/129 | 0.01306 | 0.07640 | 0.000012 | 0 |
| 1 | llama | 0 | 129/129 | 0.07886 | 0.39296 | 0.000699 | 0 |
| 2 | nnjava | 1 | 129/129 | 0.01306 | 0.07640 | 0.000012 | 0 |
| 2 | llama | 0 | 129/129 | 0.07886 | 0.39296 | 0.000699 | 0 |

The changed-split gate requires finite logits, RMS error ≤0.15, maximum absolute error ≤1, KL(reference‖candidate) ≤0.01 nats, and each top prediction within the other vector’s top five at every position. Passing this gate supports the tested sequence. Automatic promotion of a different summation order would require an explicit precision contract and a reproducible selection policy.

## K/V projection screen

Four candidates crossed scalar or 16-byte vector weight loads with 64 or 256 threads per workgroup. Each SIMD group computed one output, with the stock SKINNY summation order. Each role used real checkpoint weights and the same saved activations. Both fresh JVMs ran 20 adjacent pairs per candidate with balanced order. The screen required at least 1% median savings, a gain in both orders and 15/20 wins in each process.

| Role | Selected loads / threads | Fork 1 GPU saving | Fork 2 GPU saving | Wins by fork | Median ms saved across role calls |
| --- | --- | --- | --- | --- | --- |
| Q4_K K | Scalar / 64 | 41.8% | 41.6% | 19/20, 20/20 | 0.699 |
| Q4_K V | Scalar / 64 | 41.7% | 41.7% | 20/20, 20/20 | 0.352 |
| Q6_K V | Vector / 64 | 45.0% | 45.0% | 20/20, 20/20 | 0.476 |

All 2,048 archived stock/candidate tensor comparisons matched their frozen FP16 bytes. Independently, the CPU fixed-order reference matched 128 Q4_K K rows, 64 Q4_K V rows and 64 Q6_K V rows across the 32 layers. The complete-model arm applied the selected variants together. Their individual end-to-end contributions remain unmeasured.

## Attention scheduling and KV page lookup

Each occupied-4K trajectory visited 4,097–4,224 visible keys in order, using 32 query heads, eight KV heads, eight independent layer buffers and 64-token pages. The frozen 2×2 comparison varied split width and whether the kernel reused page bases between score and value loops. At 4,097 keys, changing 256 to 128 keys per split raises the workgroup count from 136 to 264. Both settings have one valid key in their final split.

| Input seed | Page layout | Stock µs/layer | 128/256 GPU time | µs saved/layer | Paired wins |
| --- | --- | --- | --- | --- | --- |
| 8320 | fragmented | 83.97 | 0.911 | 7.48 | 8/8 |
| 8320 | linear | 84.57 | 0.916 | 7.14 | 8/8 |
| 8321 | fragmented | 84.70 | 0.914 | 7.25 | 8/8 |
| 8321 | linear | 84.81 | 0.911 | 7.56 | 8/8 |

Reusing the physical page base at fixed width gave small, variable savings. 128 keys per split had median ratios 0.989–1.000 and 22/32 paired wins. 256 keys per split had median ratios 0.994–1.000 and 19/32 paired wins. Keep the existing page lookup.

At exactly 4,224 keys the 128/256 ratios were 1.007–1.024. At 32,769 keys the range was 0.942–0.994, with 1/4 cells clearing the screen gate. The 32K measurements cover isolated calls on synthetic KV pages. A complete advancing 32K model response remains unmeasured in Step 17.

The FP64 reference covered 573,440 FP16 outputs. The maximum absolute difference was 5.92e-05. Page reuse at fixed width changed 0 outputs. Changing split width changed up to 6 of 4,096 FP16 outputs in a checked call. It changes the FP32 partial-sum order and needs its own documented precision decision before automatic routing.

## Conformance on the earlier integrated revisions

| Commit | Profile | Result | Exit | Executed | Skipped | Failures / errors | Attempts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f86607b | portable | FAIL | 1 | 294 | 290 | 1 / 0 | 1 |
| f86607b | metal | FAIL | 1 | 415 | 169 | 1 / 0 | 1 |
| f86607b | moltenvk | superseded | — | — | — | — | — |
| f86607b | lavapipe | superseded | — | — | — | — | — |
| f86607b | cross | superseded | — | — | — | — | — |
| 822b5d0 | portable | superseded | — | — | — | — | — |
| 822b5d0 | metal | superseded | — | — | — | — | — |
| 822b5d0 | moltenvk | superseded | — | — | — | — | — |
| 822b5d0 | lavapipe | superseded | — | — | — | — | — |
| 822b5d0 | cross | superseded | — | — | — | — | — |

Superseded rows identify historical profile jobs with no completed ledger. Release qualification uses the two corrected revisions above. These counts are summed once per named test class in each retained log. The lavapipe wrapper prints Vulkan test-class summaries from its Linux container. Each profile’s original exit code and log digest accompany the counts. The compact evidence contains CSV/JSON ledgers. Full local evidence also retains logs and captured vectors.

The initial source export compiled Metal executables for the new kernels and omitted SPIR-V. The project’s manifest test expected a readable SPIR-V workgroup-memory footprint, while the library correctly returned its unknown sentinel of −1 for a Metal-only entry. This failed f86607b/metal/1, f86607b/portable/1. The later revisions and their qualification results are listed above.

On the initial Metal build, `packedDownMatchesFixedOrderWithResidual` completed on the 40-core adapter and the quantized test class reported zero failures and errors. Its signed-scale, residual, CPU-reference, forced-SKINNY and reproducible-dispatch checks are independent of the later manifest failure.

## What remains

For 4K decode, use the down only route as the timing baseline for the next trial. At its measured GPU load, reaching 90% of the matched llama.cpp throughput takes a further 2.556 ms/token. Collect the remaining per-role GPU work in each engine around ordinary complete responses before choosing another shader. For long contexts, the unanswered measurement is 128 advancing calls from an occupied 32K cache with the final packages and the same native control. Measure prefix preparation separately when reporting the latency of a fresh request.

The paired trajectories, selected kernel results and test summaries are stored alongside this report. [Step 17 evidence](https://github.com/ljramones/DynamisGPU/tree/evidence-1.15/docs/evidence/benchmarks-1.15-step17)
