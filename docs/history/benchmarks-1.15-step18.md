# Step 18 · Decode from an occupied KV cache on the M4 Max

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamicGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

The baseline is NNJava 2de5ae1 with DynamisGPU’s fixed-dispatch down kernels at 45e1bbe. All whole-model timings use Llama 3.1 8B Instruct Q4_K_M, 32 distinct layers and the real vocabulary head on the 40-core M4 Max with 128 GB unified memory, macOS 27.0.1 and Temurin JDK 25.0.4. Each response advances 128 teacher-forced positions and returns 128,256 FP32 logits per call. The timing ledgers use caller wall time, including completion and readback.

## Final combined package against llama.cpp

With the combined 4K gate met, the same frozen package ran both depths against the pinned native engine in two fresh process sets. This final comparison uses the same eight balanced blocks at each depth, complete host logits, fixed token sequence and occupied prefixes as the baseline comparison.

| Occupied prefix | Combined NNJava tok/s | llama.cpp tok/s | Share of native | Gap ms/token | Mean prefix s, NNJava / llama.cpp | Saving for 90%, ms/token |
| --- | --- | --- | --- | --- | --- | --- |
| 4,096 | 53.18 | 61.36 | 86.7% | 2.507 | 6.66 / 5.99 | 0.697 |
| 32,768 | 30.80 | 35.90 | 85.8% | 4.618 | 87.73 / 84.65 | 1.524 |

Each final arm reproduced all 129 frozen full-vocabulary vectors from the down-only baseline at both depths and in both fresh process sets. The gate also compares NNJava and llama.cpp directly at every captured position. Results cover one continuation for the fixed checkpoint.

| Occupied prefix | Passing cross-engine checks in both sets | Top-token matches in both sets |
| --- | --- | --- |
| 4096 | 258/258 | 258/258 |
| 32768 | 258/258 | 258/258 |

The four-NNJava-arm trial isolates the optimization against the down baseline. These separate, contemporaneous native controls establish the final throughput comparison at each depth. The full trajectory and numerical ledgers accompany both experiments.

## Decisions

**K/V.** The same-resident crossover saved 0.460 ms/token and the packaged comparison saved 0.511 ms/token. Both passed the predefined timing gate.

**Batched rotary-position error checks.** Against the promoted package, batching saved 2.029 ms/token (259.8 ms/response), winning 8/8 pairs. Against the same runtime with ordinary error checks it saved 2.115 ms/token. The candidate passed both timing comparisons and conformance.

The specialized K/V source in b6e73a0 matches the d64e37d GPU implementation and packaged shader resources used for the two tests. The qualified dispatch is specific to eligible fixed, aligned single-token Metal projections on the 40-core M4 Max. Step 17 ran all five conformance profiles on d64e37d. Step 18 independently confirmed the affected source trees and artifacts and timed the packaged model. The general recorded-command API retains replaceable bindings and workgroup sizes. The local integrated GPU tree at 92632de8 is identical to tested combined revision 462d84c3. The matching NNJava source is 2438b75a on perf/step18-rope.

## K/V at 4K

| Comparison | ms saved/token | Median | Wins | Fresh process sets | Baseline first | Candidate first | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| One resident NNJava graph | 0.460 | 0.454 | 8/8 | 0.513 / 0.407 | 0.517 | 0.403 | Pass |
| Unmodified packages | 0.511 | 0.504 | 8/8 | 0.531 / 0.491 | 0.371 | 0.651 | Pass |

| 4K comparison | Down only, tok/s | Down + K/V, tok/s | Time saved per 128 calls |
| --- | --- | --- | --- |
| Same graph | 52.95 | 54.27 | 58.9 ms |
| Packaged | 52.85 | 54.32 | 65.4 ms |

In the packaged four-arm run the pre-down stock package delivered 51.30 tok/s and the native control delivered 78.85 tok/s. The down plus K/V package reached 68.9% of that same-block native throughput. The native rate varies substantially across campaigns, so the paired NNJava latency saving is the appropriate measure of the change.

The crossover switched only K and V on one resident graph. Both routes held the same weights, restored the same prefix and used the specialized down projections. Each fresh JVM alternated the execution order. In the packaged experiment, stock NNJava, specialized down, down plus K/V, and llama.cpp occupied each of four timing slots once per process set. Every directed within-block predecessor occurred once per set. Each timing had an immediate same-arm warm response. Seven of eight wins and positive mean savings in both process sets were required in each experiment.

An independent untimed trace observed 48 Q4_K and 16 Q6_K specialized K/V dispatches per candidate token. Both arms used 16 down dispatches per format and 32 fused up/gate dispatches. The two K/V choices were checked against the frozen full-vocabulary outputs at every advancing position and at the prefix. The two-process repetitions evaluate timing order on a single token sequence.

## RoPE error checks

Each query and key rotation receives a distinct error slot. The candidate clears the submission-owned buffer once, downloads it once and parses the slots in check order. Independent submissions own independent storage. The model uses batching for single-token submissions and continues to use the existing checked path during prefill.

| Native Metal events per token | Promoted package | Batched |
| --- | --- | --- |
| RoPE dispatches | 64 | 64 |
| Fills | 64 | 1 |
| All downloads, including logits | 65 | 2 |
| Blits, including uploads | 131 | 5 |
| Blits that ended a compute encoder | 97 | 1 |
| Compute encoders opened | 97 | 1 |
| Command buffers committed | 1 | 1 |

This trace covered 4,097 and 4,098 visible keys. Native events were recorded on separate, untimed calls. The large 513,024-byte readback returns the complete logit vector. Reducing transfer count keeps those logits and the per-operation error checks intact.

| Packaged arm | ms/token | tok/s |
| --- | --- | --- |
| Promoted down | 18.780 | 53.25 |
| Revised runtime, ordinary checks | 18.865 | 53.01 |
| Revised runtime, batched checks | 16.751 | 59.70 |

The two process sets saved 2.045 and 2.014 ms/token against the promoted package. Stock-first pairs saved 1.975 and candidate-first pairs 2.083. Against ordinary checks in the revised runtime the batch won 8/8. The complete hardware conformance receipts and targeted fault-test results accompany the candidate.

Before starting the RoPE timings, the schedule included two additional blocks per process set so each of the three arms occupied every slot twice. Over all twelve blocks the saving was 2.038 ms/token vs promoted down (12/12 wins) and 2.077 vs the same-runtime control (12/12). Ten wins and positive mean savings in each set were required for this sensitivity check.

## Promoted down at 4K and 32K

| Occupied prefix | Engine | Decode ms/token | Decode tok/s | Mean prefix seconds | Prefix seconds by fresh process |
| --- | --- | --- | --- | --- | --- |
| 4096 | nnjava | 20.486 | 48.81 | 7.06 | 6.92, 7.20 |
| 4096 | llama | 16.401 | 60.97 | 6.27 | 6.01, 6.54 |
| 32768 | nnjava | 33.811 | 29.58 | 92.05 | 95.84, 88.27 |
| 32768 | llama | 28.013 | 35.70 | 81.49 | 79.02, 83.95 |

Both engines used the same checkpoint and token IDs at each depth. Prefix time starts on the resident model and ends when the prefix is ready. The 4K and 32K rates describe generating from an occupied cache. The four engine/depth combinations rotated through the timing slots. An ordinary trajectory uses the deployed attention selector, including the 256-key split in the measured advancing 4K range.

The mean gap to llama.cpp was 4.085 ms/token at 4K and 5.798 ms/token at 32K, a change of 1.713 ms/token. Growing the prefix added 13.326 ms/token to NNJava and 11.613 to llama.cpp.

| Depth | Numerical checks passed | Top token agreement | Distinct failing positions |
| --- | --- | --- | --- |
| 4096 | 258/258 | 258/258 | [] |
| 32768 | 258/258 | 258/258 | [] |

At 4K the prior frozen capture covers all 129 positions. At 32K the historical reference retains five positions per engine; the new archive retains all 129 per engine in each fresh set and compares NNJava with llama.cpp on every position. The cross-engine numerical check requires finite full-vocabulary logits, RMS error ≤0.15, maximum absolute error ≤1.0, KL divergence ≤0.01 nats and each engine’s top token in the other engine’s top five. Exact top-token agreement is reported separately.

At 4,096 tokens, 129/129 distinct positions passed all cross-engine numerical checks. Worst KL divergence was 0.00063265 nats.

At 32,768 tokens, 129/129 distinct positions passed all cross-engine numerical checks. Worst KL divergence was 1.0726e-05 nats.

At 4,096 occupied tokens, NNJava delivered 80.1% of the matched native throughput. The mean 128-call response took 2.622 s in NNJava and 2.099 s in llama.cpp. Reaching 90% of this same-run reference would require saving 2.263 ms/token in the measured down-only package.

At 32,768 occupied tokens, NNJava delivered 82.9% of the matched native throughput. The mean 128-call response took 4.328 s in NNJava and 3.586 s in llama.cpp. Reaching 90% of this same-run reference would require saving 2.685 ms/token in the measured down-only package.

## Sparse GPU profiles

Each sparse run has ordinary public-response controls before and after it. Per-role sums are diagnostic estimates. The ordinary paired wall times above determine the application-level depth effect.

| Engine | Role | 4K GPU ms | 32K GPU ms | Change ms | All strata covered |
| --- | --- | --- | --- | --- | --- |
| nnjava | attention | 2.870 | 14.587 | 11.717 | True |
| nnjava | ffn_down | 2.914 | 3.324 | 0.410 | True |
| nnjava | ffn_up_gate | 4.460 | 5.412 | 0.952 | True |
| nnjava | kv_write | 0.134 | 0.157 | 0.023 | True |
| nnjava | norm | 1.031 | 1.214 | 0.183 | True |
| nnjava | out_residual | 1.038 | 1.316 | 0.278 | True |
| nnjava | qkv | 2.384 | 3.514 | 1.130 | True |
| nnjava | rope | 0.241 | 0.285 | 0.044 | True |
| nnjava | vocab | 0.945 | 1.198 | 0.253 | True |
| llama | attention | 2.004 | 11.609 | 9.606 | True |
| llama | ffn_down | 3.598 | 3.791 | 0.194 | True |
| llama | ffn_up_gate | 5.848 | 6.087 | 0.239 | True |
| llama | other | 1.468 | 1.538 | 0.070 | True |
| llama | out_projection | 1.007 | 1.062 | 0.054 | True |
| llama | qkv | 2.009 | 2.064 | 0.055 | True |
| llama | vocab | 1.080 | 1.086 | 0.006 | True |

| Engine | Occupied prefix | Profiled / ordinary wall by repetition | Profiling timing check |
| --- | --- | --- | --- |
| nnjava | 4096 | 0.996× / 1.006× | Pass |
| nnjava | 32768 | 0.994× / 0.977× | Pass |
| llama | 4096 | 0.993× / 0.991× | Pass |
| llama | 32768 | 1.012× / 1.034× | Pass |

## Where the next kernel experiment belongs

For 32K latency, start with attention. Its diagnostic time grew from 2.87 to 14.59 ms/token in NNJava and 2.00 to 11.61 ms/token in llama.cpp. NNJava’s attention growth exceeded the native increase by 2.11 ms. The separate ordinary wall-time gap widened by 1.71 ms. The profiles were taken in different runs, with changes even in fixed-size projections, so that difference cannot be assigned exactly to one kernel.

Keep the existing 256-key split for the qualified decode path. Test the next attention candidate on the advancing 32,769–32,896 visible lengths, with the promoted short-context changes active, and bracket it with ordinary public decode. Add an independent sequence and check the full logits before broadening a default. Report the fresh-prefix cost alongside occupied-cache throughput.

## Both changes in one package

After the independent gates passed, a separate four-arm 4K run tested the combined effect. Every arm used the same corrected runtime and Metal bridge. Two fresh process sets balanced arm order, slots and predecessors. The preregistered decision required the combination to win at least seven of eight pairs against both down-only and the fastest individual arm, with positive mean savings in both sets.

| 4K package | ms/token | tok/s |
| --- | --- | --- |
| Down | 18.908 | 52.89 |
| Down + K/V | 18.350 | 54.50 |
| Down + batched checks | 17.072 | 58.58 |
| Down + K/V + batched checks | 16.675 | 59.97 |

| Combined compared with | Mean ms saved | Paired wins | Mean ms saved in each process |
| --- | --- | --- | --- |
| down | 2.233 | 8/8 | 2.242 / 2.224 |
| kv | 1.675 | 8/8 | 1.797 / 1.553 |
| batch | 0.397 | 8/8 | 0.455 / 0.339 |

The combined gate passed. All 1,032 vector digests matched. The measured departure from additive savings was -0.161 ms/token. The joint run contained NNJava arms only.

| Combined revision 462d84c33 | Executed tests | Exit | Outcome |
| --- | --- | --- | --- |
| portable | 301 | 0 | Pass |
| metal | 428 | 0 | Pass |
| moltenvk | 427 | 0 | Pass |
| lavapipe | 173 | 0 | Pass |
| cross | 4 | 0 | Pass |

## Validation and reproducibility

RoPE candidate source revisions are DynamisGPU 915566d9677b72b2df329b796baafaed866cc71e and NNJava 2438b75a49ac6c545187199f0326e038a8f01665. The CPU regressions cover ordered error reporting with ordinary and batched checks interleaved, malformed readback length, released native jobs and abandoned buffers. Targeted GPU tests exercise failing positions, concurrent submissions, recovery and buffer ownership.

| Candidate profile | Executed | Failures/errors | Exit |
| --- | --- | --- | --- |
| cross | 4 | 0 | 0 |
| fault-lavapipe | 2 | 0 | 0 |
| fault-metal | 2 | 0 | 0 |
| fault-moltenvk | 2 | 0 | 0 |
| lavapipe | 173 | 0 | 0 |
| metal | 426 | 0 | 0 |
| moltenvk | 426 | 0 | 0 |
| portable | 300 | 0 | 0 |

The first full lavapipe run exited 0, and the test runner reported zero failures. The qualification script initially rejected it because two other tests in VulkanInferenceTest were skipped. A repeat retained the per-test XML, allowing the two required batched fault and ownership tests to be checked individually. The repeat’s XML closing tag and output delimiter were on one line. Rescoring that same SHA-256-verified log confirmed both required tests passed and that the two skips were benchmark and topKBenchmark. The archive retains both initial receipts, the XML and the corrected score.

All GPU stages used the shared hardware lock. Complete trajectory times were divided by 128 and pooled across blocks before converting to tokens per second. Error instrumentation and sparse profiling were disabled in the ordinary timing arms. These are warm measurements on one model, machine and sequence. Raw power differences, thermal throttling and cross-device performance were not isolated.

For local reproduction, use the NNJava branch perf/step18-rope with the eligible DynamisGPU revision, build the Metal native package, and follow nnjava-gguf-metal/README.md to install the GPU artifacts in a private Maven repository. The frozen classpath and JAR SHA-256 ledgers identify the exact combinations used here. The fixture enabled FP16 reconstruction for 512-token prefill chunks; all measured continuation calls use the normal packed decode route.

The compact review includes per-token and per-block ledgers, numerical checks, native event counts, the input provenance, fault and conformance receipts, and source changes. The large local raw files are archived separately.
