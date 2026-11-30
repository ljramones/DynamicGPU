# Step 21 isolated attention checks

We compared 4,096 FP16 channels at 130 successive visible lengths (4,096–4,225) on two seeds and two page layouts, totaling 2,129,920 values per package. Every FP16 output matched stock, every per-length independent FP64 check passed, and all 32 public mutable-recording checks agreed. The raw recording test also compared six geometry changes at FP32 split-partial precision.

| Page layout | Ordinary median GPU ratio | Ordinary wins | Profiled main median ratio | Profiled combine median ratio |
|---|---:|---:|---:|---:|
| linear | 0.9419 | 9/12 | 0.9245 | 0.9655 |
| fragmented | 0.9456 | 9/12 | 0.9432 | 0.9997 |

Each pair compares complete 128-call windows on two layers. The stock and candidate arms alternated first across six pairs per seed; the two profiling modes each had their own excluded warm pair. Timings refer to isolated work measured with identical instrumentation on both arms. The normal model response determines admission.
