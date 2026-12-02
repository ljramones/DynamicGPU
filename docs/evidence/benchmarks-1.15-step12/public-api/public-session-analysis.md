# Packaged NNJava checkpoint inference

The optional Java 25 artifact runs Llama 3.1 8B Instruct Q4_K_M on native Metal. It retains all 32 real layers, the Q6_K vocabulary head and a single FP16 KV cache. Every measured decode returns 128,256 FP32 logits to its Java caller. The run permits FP16 reconstruction of eligible matrices in 512-row prefill batches. The public default uses packed weights.

| Occupied prefix | Model ready | First BOS to logits | Prefix to logits | Teacher-forced tok/s | Sampled tok/s, full interval | Sampled tokens / seconds | Trajectories / EOG |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 13.63 s | 90.1 ms | 6.17 s (664.0 tok/s) | 51.11 | 43.90 | 26,368 / 600.61 s | 206 / 0 |
| 32,768 | 13.66 s | 183.5 ms | 99.47 s (329.4 tok/s) | 27.39 | 26.64 | 16,000 / 600.53 s | 125 / 0 |

Model-ready time begins at the public open call. The launcher hashed the checkpoint before opening it, warming the file cache. The first-token call uses the first fixture ID on an empty session and includes first-use GPU work. The separate full-prefix time uses a fresh session on the same resident model and returns its final logits.

The 32K prefix inserts 28,672 frozen technical-document tokens after BOS, then uses the same recent 4K history and supplied 128-token suffix. Each teacher-forced trajectory feeds those same 128 supplied IDs. Each sampled trajectory starts from the retained prefix and its cached last logits, uses temperature 0.7 and a fresh deterministic seed, and feeds its own selected IDs back until native EOG or 128 outputs. Each output, including EOG, gets a full model step. Within a trajectory the context advances on every token. Reusing the prefix bounds context growth across the ten-minute window. The full-interval rate includes truncating each trajectory back to the retained prefix, sampler creation, and measurement file writes. The in-trajectory rate includes host sampling, GPU work, completion and all host readbacks. It excludes between-trajectory work.

## 4,096 occupied tokens

Opening and GGUF validation took **33.4 ms**, CPU matrix repacking **12383.5 ms**, GPU upload and waits **835.2 ms**, and range scans **93.2 ms**. Other model initialization took **287.5 ms**. 224 layer matrices were eligible for direct prefill.

The Java CPU sampler averaged **0.557 ms/token**, 2.4% of the full sampled interval. It validates the vocabulary logits, evaluates temperature-scaled probabilities and samples with a per-trajectory SplittableRandom stream. First selection from available prefix logits averaged **0.535 ms**. The first completed decode averaged **22.76 ms**. In-trajectory throughput was **43.90 tok/s**.

All **5** vectors retained by this matched native run cleared the frozen check and matched the earlier NNJava runner bit for bit. Worst KL was **0.000135651 nats** and worst RMS was **0.0335123**. Top-1 matched at 5/5. The consumer verified foreign-thread rejection, valid owner and session reuse, close, prefix truncation, seeded repetition and caller-supplied stops. The sequence and strict model-level precision limits remain as documented in the module.

The legacy 4K supplement verified both vector hashes at all nine Step 10 positions. Every public vector was bit-identical to the previously scored NNJava output, with its original matching native reference. Top-1 and the top-ten set agreed at all nine positions. The maximum KL across those nine was **0.000261085 nats**.

| Minute interval | Tokens | Tok/s |
|---|---:|---:|
| 1 | 2,949 | 49.15 |
| 2 | 2,679 | 44.65 |
| 3 | 2,487 | 41.45 |
| 4 | 2,527 | 42.12 |
| 5 | 2,591 | 43.18 |
| 6 | 2,637 | 43.95 |
| 7 | 2,636 | 43.93 |
| 8 | 2,611 | 43.52 |
| 9 | 2,612 | 43.53 |
| 10 | 2,612 | 43.53 |
| 11 (0.61 s) | 27 | 44.37 |

Throughput in the windows ending at the final timestamp was 1 min 43.55 tok/s, 3 min 43.53 tok/s, 5 min 43.69 tok/s.

## 32,768 occupied tokens

Opening and GGUF validation took **30.7 ms**, CPU matrix repacking **12403.6 ms**, GPU upload and waits **822.7 ms**, and range scans **93.0 ms**. Other model initialization took **309.3 ms**. 224 layer matrices were eligible for direct prefill.

The Java CPU sampler averaged **0.560 ms/token**, 1.5% of the full sampled interval. It validates the vocabulary logits, evaluates temperature-scaled probabilities and samples with a per-trajectory SplittableRandom stream. First selection from available prefix logits averaged **0.533 ms**. The first completed decode averaged **37.63 ms**. In-trajectory throughput was **26.64 tok/s**.

All **5** vectors retained by this matched native run cleared the frozen check and matched the earlier NNJava runner bit for bit. Worst KL was **2.1381e-07 nats** and worst RMS was **0.0479417**. Top-1 matched at 5/5. The consumer verified foreign-thread rejection, valid owner and session reuse, close, prefix truncation, seeded repetition and caller-supplied stops. The sequence and strict model-level precision limits remain as documented in the module.

| Minute interval | Tokens | Tok/s |
|---|---:|---:|
| 1 | 1,531 | 25.52 |
| 2 | 1,522 | 25.37 |
| 3 | 1,561 | 26.02 |
| 4 | 1,610 | 26.83 |
| 5 | 1,630 | 27.17 |
| 6 | 1,632 | 27.20 |
| 7 | 1,620 | 27.00 |
| 8 | 1,630 | 27.17 |
| 9 | 1,625 | 27.08 |
| 10 | 1,624 | 27.07 |
| 11 (0.53 s) | 15 | 28.48 |

Throughput in the windows ending at the final timestamp was 1 min 27.08 tok/s, 3 min 27.11 tok/s, 5 min 27.11 tok/s.
