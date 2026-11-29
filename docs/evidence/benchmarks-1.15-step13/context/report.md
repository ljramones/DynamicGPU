# Interleaved fused NNJava and llama.cpp decode at 4K and 32K

Both engines ran the same checkpoint and frozen 128-token continuation after real occupied prefixes. Logits from the ten retained positions passed the published numerical limits and reproduced the corresponding Step 12 raw bytes on both engines. Each call returned 128,256 FP32 logits. All four contexts stayed resident. One engine executed at a time. The eight blocks each contained all four treatments, balancing engine and depth across the running order. The complete 128-token trajectory includes normal Java allocation and host readback. Each engine recorded its own monotonic wall time.

| Context and engine | Aggregate tok/s | Mean ms/token | Across-block p10–p90 (ms/token) | First 4 / last 4 (ms/token) |
|---|---:|---:|---:|---:|
| 4,096, nnjava | 46.76 | 21.388 | 21.002–21.822 | 21.363 / 21.413 |
| 4,096, llama | 61.47 | 16.267 | 15.391–16.730 | 15.869 / 16.665 |
| 32,768, nnjava | 28.28 | 35.362 | 34.899–35.780 | 35.402 / 35.321 |
| 32,768, llama | 35.47 | 28.194 | 27.402–28.858 | 28.382 / 28.006 |

| Paired difference | Mean (ms/token) | Block range (ms/token) |
|---|---:|---:|
| NNJava minus llama.cpp at 4K | +5.121 | +4.365 to +6.272 |
| NNJava minus llama.cpp at 32K | +7.168 | +6.550 to +8.072 |
| NNJava 32K minus 4K | +13.973 | +13.186 to +14.927 |
| llama.cpp 32K minus 4K | +11.927 | +10.355 to +13.279 |
| How much the engine gap changes from 4K to 32K | +2.047 | +0.606 to +3.120 |

The block is the replication unit. The eight consecutive blocks describe variation on this machine during this run. The reported ranges are descriptive. The four treatment processes remained resident throughout the comparison. The reference readback copies into a reusable native array. The public Java entry point returns a fresh float array. [Paired contrasts](block-contrasts.csv)

## Diagnostic GPU dispatch times

Collected after ordinary timing in the same JVMs and from the same resident prefixes. Each depth had four positions traced twice. Unprofiled controls bracketed each trace and the depth order alternated. The 32 fused FFN dispatches per traced token and the byte-identical selected logits were verified. Stage sums can overlap. Only the ordinary complete trajectory is used for the throughput comparison.

| Dispatch group | 4K mean ms | 32K mean ms | Difference ms |
|---|---:|---:|---:|
| KV write | 0.139 | 0.151 | +0.013 |
| Q4_K fused up/gate | 4.815 | 5.642 | +0.828 |
| attention | 3.114 | 15.079 | +11.965 |
| normalizations | 1.071 | 1.167 | +0.097 |
| other layer projections | 7.741 | 9.652 | +1.912 |
| rope | 0.247 | 0.281 | +0.034 |
| vocabulary head | 1.056 | 1.248 | +0.193 |

At 4,096, the median profiled/ordinary wall-time ratio was 1.051× (range 1.011–1.190×).
At 32,768, the median profiled/ordinary wall-time ratio was 1.111× (range 0.972–1.648×).

The measured Apple machine, Java version, driver hashes, source tree, binary hashes, frozen input IDs and thermal/swap observations are preserved with the raw trajectory evidence. These are advancing supplied tokens. Generative sampling and fresh-prefix setup have different timing contracts. [Ordinary summary](ordinary.json) · [Matched trace controls](profile-controls.csv) · [Diagnostic dispatch groups](profile-stages.csv)
