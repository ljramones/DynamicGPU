# DynamisGPU and NNJava Step 12 on the M4 Max

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamicGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

**Keep the single-token Q4_K up/gate fusion. Keep 512-token FP16 weight reconstruction opt-in.** On the real Llama 3.1 8B Instruct Q4_K_M checkpoint, the reversed-order confirmation took ordinary NNJava decode from **46.05 to 48.99 tok/s** at an occupied 4K context. Fusion won all eight paired 128-token trajectories across the two fresh processes, and both implementations produced identical logits on every advancing token. The confirmation saved 1.30 ms/token at the caller. Both prefill precision routes exceeded the frozen cross-engine numerical limit at the same two independent prompt positions. Precision and throughput therefore have separate decisions.

The hardware was the 40-core Apple M4 Max with 128 GB unified memory. Every GPU job used the benchmark lock. Timings quoted for native inference come from the same checkpoint with 32 distinct layers, the actual 128,256-token Q6_K output projection and host-visible logits. The comparison measures specific workloads and runtime configurations. The synthetic repeated-layer soak in earlier reports describes a different workload.

## One dispatch for up, gate and SwiGLU

Each arm used the same 32 distinct GGUF layers, checkpoint, FP16 KV, fixed teacher-forced tokens, explicitly enabled 512-row reconstruction, ordinary checked submissions and 128,256 host-visible FP32 logits per step. Stock runs up, rounds it to FP16, then feeds that value into gate in the same command buffer. The fused shader reads both packed Q4_K matrices, rounds up to FP16 internally, then applies the stock gate epilogue. The test compared the gated FP16 values per layer, the nine frozen full-vocabulary vectors and all 128 advancing output hashes. GPU jobs were serialized.

| Fresh process | Stock / fused µs per up–gate pair | Isolated GPU saving across 32 layers | Stock / fused decode tok/s | Caller ms/token saved | Trajectories won |
|---|---:|---:|---:|---:|---:|
| Initial | 176.82 / 140.24 | 1.171 ms | 37.26 / 43.91 | +4.064 | 4/4 |
| Reversed order | 174.81 / 140.42 | 1.101 ms | 46.05 / 48.99 | +1.303 | 4/4 |

| Process | Initial arm for each pair | Caller savings by pair (ms/token) | Unchanged prefill control range |
|---|---|---|---:|
| Initial | stock, fused, fused, stock | +1.613, +4.873, +6.679, +3.092 | 870–1988 ms |
| Reversed order | fused, stock, stock, fused | +1.148, +0.959, +0.830, +2.277 | 710–951 ms |

The process and pair are the replication units. The 128 tokens in a trajectory share the same machine state and context. Each control and candidate pass still logically reads 2.114 GB of packed FFN weights. Fusion removes one dispatch per layer and the intermediate up vector write and read (1.75 MiB/token). The trial also changes weight-load organization, so the timing cannot distinguish those contributions. The initial process showed substantial variation in the common prefill control. Do not attribute its entire caller delta to time inside the shader. [Initial rounds](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/fusion-first/trials.csv) · [Reversed rounds](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/fusion-mirror/trials.csv) · [Protocol](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/fusion-harness/fusion-protocol.md)

## Independent prefill qualification

Three new sources supplied independent 512-token prefixes and 64 advancing tokens each. llama.cpp screened 1,728 positions before seeing NNJava output. The retained 45 positions include close top-two decisions and fixed anchors. Each comparison uses the entire 128,256-logit vector. Selecting close decisions makes the fraction of top-token changes sensitive to small perturbations. It cannot estimate a natural text error rate.

| Comparison | Passes | Same top token | Same top-ten set | Maximum KL (nats) |
|---|---:|---:|---:|---:|
| llama.cpp vs packed NNJava | 43/45 | 37/45 | 37/45 | 0.021741 |
| llama.cpp vs reconstruction | 43/45 | 38/45 | 38/45 | 0.022961 |
| Packed vs reconstruction | 45/45 | 44/45 | 44/45 | 0.000221 |

All 21 checked post-prefill decode positions passed. The two cross-engine failures were legal-text prefix position 388 and technical-text prefix position 102. Both crossed the original KL limit of 0.01, with both routes reversing the native top two. The controller stopped before independent prompt timing. The one-second saving measured on Step 10's 512-token text remains specific to that benchmark. [All frozen comparisons](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/prefill/scores/metrics.csv) · [Prompt selection](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/prefill/reference-selection.json)

Requesting one native output instead of a whole batch retained the same two failures. In a second probe the GPU and CPU copies of the normalized vectors were captured without changing any recorded same-engine logits. Replaying the two leading output rows with known weights explained essentially the entire signed margin change from the input to the vocabulary projection. Legal shifted −0.430115 logits, of which −0.430114 was already present in the head input. Technical shifted −0.309437 logits, also present in the input. Separately rounding llama.cpp’s final vector to FP16 preserved both native choices. This gives a concrete next trace point: compare the residual entering the final normalization and then earlier layers until the difference appears. [Numerical controls and decomposition](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/prefill/prefill.md) · [Row weights and capture checks](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/prefill/head/decomposition.json)

A final CPU replay checked all 128,256 output rows. With the same CPU head applied to the two captured normalized vectors, legal KL was 0.02163806 versus 0.02163826 in the matched single-output controls. Technical KL was 0.01105682 in both. Each GPU projection matched the CPU replay of its own input within 0.000002 absolute logits. These are single-output control values; the original 45-position gate used batched native outputs and is reported above. The vocabulary head is quantitatively excluded as the source of these two KL failures. [Full-vocabulary replay](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/prefill/head/full/comparisons.csv)

## Advancing 128 real-checkpoint tokens at 4K and 32K

Each engine populated the entire prefix first. The long fixture retains the same last 4,095 prefix tokens and identical 128 continuation token IDs. NNJava used stock packed one-row decode and explicitly permitted 512-row reconstruction during prefix setup. Both engines returned the full vocabulary. Four ordinary trajectory pairs used both orders. Native and NNJava cross-engine comparisons therefore refer to the two stock decode implementations. The fusion and sampled-generation measurements have separate controls.

| Occupied prefix | NNJava tok/s | llama.cpp tok/s | NNJava ms/token | llama.cpp ms/token | Accepted vectors | Maximum KL |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 46.66 | 75.98 | 21.430 | 13.162 | 5/5 | 0.000136 |
| 32K | 24.28 | 31.76 | 41.190 | 31.482 | 5/5 | 2.14e-07 |

Extending the matched context added 19.759 ms/token to NNJava and 18.319 ms/token to llama.cpp on these runs.

| NNJava GPU stage, diagnostic | 4K ms | 32K ms | Difference (ms) |
|---|---:|---:|---:|
| attention and KV | 3.029 | 16.926 | +13.896 |
| final-norm | 0.016 | 0.022 | +0.006 |
| layer Q4K products | 10.298 | 15.766 | +5.468 |
| layer Q6K products | 2.464 | 3.526 | +1.063 |
| normalization | 1.054 | 1.292 | +0.237 |
| rope | 0.244 | 0.311 | +0.067 |
| vocabulary | 0.942 | 1.412 | +0.470 |

The four traced positions have unprofiled controls immediately before and after the instrumented group. Profiling changes execution. Stage durations can overlap. Only the ordinary wall span counts for throughput. The 4K and 32K jobs ran serially in this order, so machine drift can affect the depth difference. The first 4K attempt captured the five correct vectors, then stopped on a host scorer interface error. The controller was corrected before the complete 4K rerun. [Protocol](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/context-harness/protocol.md) · [Per-engine pairs and traced overhead](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/context-summary.json)

## Packaged NNJava model and session

The optional Java 25 GGUF module exposes a checkpoint tokenizer, a model and an advancing KV session for this Llama 3.1 8B Q4_K_M mapping on native M4 Max Metal. The default precision reads packed weights. Explicit permission enables reconstruction at 512 rows. The released Maven artifacts do not include these branches. The run used the private version recorded in the JAR manifest and environment receipts.

| Prefix | Startup and first use | Full-prefix prefill | Teacher-forced tok/s | Sampled tok/s | Sampled tokens | Trajectories / EOG stops |
|---|---|---:|---:|---:|---:|---:|
| 4K | [Breakdown](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/public4k/startup.csv) | 6.17 s | 51.11 | 43.90 | 26,368 | 206 / 0 |
| 32K | [Breakdown](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/public32k/startup.csv) | 99.47 s | 27.39 | 26.64 | 16,000 | 125 / 0 |

The sampled window repeatedly restored an occupied prefix, sampled at temperature 0.7 with recorded seeds, and fed each chosen token back through the model. Each trajectory stopped at the native EOG or 128 tokens. The sampled rate uses the actual number generated and includes CPU selection and the subsequent full vocabulary readback. Load and prefix creation have separate timings. This differs from the teacher-forced benchmark that supplies the next ID. The shared fixture gates each public run against native logits and verifies byte identity with the independent NNJava control before timing.

The inclusive 4K window returned 26,368 tokens in 600.61 seconds (43.90 tok/s). The 32K window returned 16,000 in 600.53 seconds (26.64 tok/s). Each warm window reused its full prefix and generated separate 128-token continuations. Neither window encountered an EOG. The final three minutes averaged 43.53 and 27.11 tok/s, respectively. Model setup took 13.63–13.66 seconds with the model file recently hashed and thus in the OS cache, including approximately 12.4 seconds of CPU repacking. The public precision choice was explicit for these two timing windows. The public default allocated zero reconstruction weights, matched all nine original packed vectors byte for byte, and completed a 128-token sampled trajectory. The distributed text example returned “Jupiter” to the raw prompt “The largest planet is”. [Per-minute rates, complete startup and sampling cost](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/public-api/public-session-analysis.md) · [Nine-position 4K raw-byte check](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/public-api/public4k-legacy-nine.json)

## Which selector changes qualified

The broad frozen candidate reached the 1.15× GPU-time threshold on 98/98 held-out hardware cases. A second rule applied to each changed family: every changed case had to save at least 5% of median paired wall time and win at least ten of twelve rounds over the old forced choice. Dense batch four, ordinary-B five-row, and quantized batch-one changes failed that rule in some positions. The final production subset keeps the previous choices for those entire families. No holdout was used for another fit.

| Actual public AUTO on final subset | Cases | Above 1.15× fastest eligible GPU kernel | Worst ratio |
|---|---:|---:|---:|
| Metal dense | 21 | 1 | 1.195× |
| Metal Q6_K | 28 | 3 | 1.986× |
| MoltenVK dense | 21 | 2 | 1.170× |
| MoltenVK Q6_K | 28 | 2 | 1.398× |

The final public selector passed the speed threshold in 90/98 cases. It made all 98 expected choices and all 44 retained choice changes improved by at least 5%, winning all 12 rounds apiece. Median new/old caller time was 0.543× on 12 dense batch-two changes. For batch-four BF16 Q6_K it was 0.407× on seven Metal cases and 0.802× on four MoltenVK cases. The eight full-grid misses were in families that reverted. The largest was a batch-one BF16 Q6_K product at M=14, N=3,239, K=6,144. This keeps the broad selector release gate open while establishing the value of the narrower changes. These rules choose between existing summation orders, so changed AUTO choices can change low bits. Forcing the algorithm or enabling reproducible mode pins the order. [Per-family results and held-out comparisons](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/selectors/report.md) · [Production patches](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/source/integrated-selector.patch)

## Library qualification and reproducibility

| Integrated profile | Executed tests | Profile skips | Failures | Errors |
|---|---:|---:|---:|---:|
| portable | 296 | 289 | 0 | 0 |
| metal | 416 | 169 | 0 | 0 |
| moltenvk | 419 | 166 | 0 | 0 |
| cross | 4 | 0 | 0 | 0 |
| lavapipe | 170 | 19 | 0 | 0 |

An earlier integrated pass used a test that still expected the old batch-two Q6K cutoff at K=8,192. The corrected test independently checks the 1,600-column short-K boundary and each backend’s long-K boundary on both sides, including K=5,632 and 8,192. The production selector and kernels were identical between these revisions. The raw archive retains both attempts. All five final profiles ran on product commit `28c8e623b87c52ec95cd45ce33701250a9ac022c`. The hardware conformance fixture compares dependent SKINNY and fused FP16 results and checks the fixed-order up projection against the CPU reference. Other backends exercise the unsupported-path guard. The native KV lifetime checks require four pools released and 512 copied bytes preserved on Metal, MoltenVK and lavapipe. The scoped NNJava module passed seven CPU tests and both external example callers compiled against its packaged JAR. Native 4K/32K qualification is separate from the library profiles. [Commands, counts and logs](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/conformance/conformance.csv) · [Source revisions](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/source-revisions.json) · [Consumer documentation](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/public-api/README.md)

## Decisions and the next Apple run

- Retain the narrowly shaped fusion for a native M4 Max, one-row FP16 input/output, two 14,336 × 4,096 Q4_K matrices and ordinary SKINNY eligibility. The fresh reversed-order process is the better planning figure. It gained 1.30 ms/token at 4K while the two arms had almost identical prefill throughput. All four trajectories improved in each process. Keep the stock projection kernels for all ordinary callers that do not match this operation, including reproducible TILED selection.
- Keep reconstruction explicit at 512 rows. The prior one-second saving was measured on the Step 10 prompt. Independent documents showed a small incremental effect from rounding packed weights and two larger reference disagreements shared with the packed implementation. The frozen numerical failure stopped new timing on those documents. Reconsider the default only after a fix or a documented model-level precision decision can be evaluated on fresh prompts.
- Use the real checkpoint and full logits for future throughput claims. At 32K the public question is how much latency a change saves across 128 advancing tokens with an occupied cache. Repeat 4K and 32K under interleaved, duration-matched load before attributing differences in projection time to context depth. Time attention/KV in the same machine state as ordinary controls. Derive bytes per token from actual cache layout and cache length. Timing alone does not measure DRAM traffic.
- Leave the Step 11 activation-sum sharing and down-projection shuffle experiments closed. Checked replay remains an experiment. Their real-model payoff is smaller or less established than the evidence motivating the precision and long-context follow-ups.
- The Apple inference results apply to this M4 Max, model mapping and runtime. A native Vulkan run on the DGX Spark needs its own device capability checks, shader qualification, selector evidence and checkpoint timings. For training, begin with a complete step trace before prioritizing mixed precision, backward attention or multi-tensor clipping.
- For startup-sensitive consumers, the public open path spends about 12.4 of 13.6 seconds repacking weights in both sessions. A cache of validated, repacked weights keyed to the exact checkpoint digest and packed-layout version could be tested against repeat-open latency and bytes on disk. Keep it on the startup backlog until a consuming application needs faster restarts.

## Source and local artifacts

DynamisGPU’s implementation, selector tests and hardware conformance fixture are on `perf/1.15-step12-qualified`. The full experiment and branch comparisons are preserved on `perf/1.15-step12-selector-review`. The public GGUF consumer is on local NeuralNetworks branch `feat/gguf-metal-session`. The packaged acceptance classpath uses Vectrix core/ML 4.0.0 and isolated DynamisGPU `1.15.0-step12-SNAPSHOT` JARs; artifact hashes are in each public environment receipt. The runtime for the public tests includes fusion. The newly retained dense and Q6_K selector families were tested separately on the final integrated revision; these batch-two and batch-four choices do not apply to this model’s batch-one graph. The isolated gate sources are on `perf/real-checkpoint-step12-fusion`, `perf/real-checkpoint-context12` and `perf/step12-prefill-qualification`. The public module, retained data and frozen measurement protocol can be examined without the 8B checkpoint. Reproduction on GPU requires the matching GGUF, captured token IDs, Java 25 and native Metal. [Source revisions](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/source-revisions.json) · [Consumer build and usage](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step12/public-api/README.md)

The compact review contains this report, paired timings, numerical metrics, stage receipts and hashes. The separate local evidence archive contains the FP32 vectors and detailed per-token logs. The local `public-runtime` directory contains the tested snapshot JARs and `Generate.java`. From that directory, this command runs the checkpoint tokenizer and samples a 32-token text continuation using packed-weight prefill. It requires the user's GGUF path and Java 25.

```sh
java --enable-native-access=ALL-UNNAMED -cp 'lib/*' Generate.java /path/to/llama-3.1-8b-instruct-q4_k_m.gguf 'The largest planet is'
```
