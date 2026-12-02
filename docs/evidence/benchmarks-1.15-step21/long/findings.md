# Step 21 · Same-resident 32K decode
Two frozen prompts ran on the resident Llama 3.1 8B Instruct Q4_K_M model, each with two fresh JVMs. Every JVM supplied four real A/B and four blinded A/A pairs. The 32,768-token prefix was prepared once. Each 512-call response followed a same-arm 512-call warmup. The timings include public full-vocabulary readback. No native reference was retimed in these same-JVM controls. The archived Step 20 native comparisons apply to matching full-vector hashes.
| Fixture and window | Stock ms/token | Exact ms/token | ms saved | Real wins | Sham median absolute ms | Real minus sham ms | One-sided randomization p |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy32 1-128 | 30.740 | 30.592 | +0.147 | 3/8 | 0.363 | -0.337 | 0.806 |
| legacy32 129-256 | 32.035 | 30.914 | +1.121 | 7/8 | 0.877 | +0.799 | 0.139 |
| legacy32 257-384 | 32.432 | 31.059 | +1.373 | 8/8 | 0.374 | +0.776 | 0.083 |
| legacy32 385-512 | 32.185 | 31.116 | +1.069 | 6/8 | 0.519 | +0.959 | 0.083 |
| legacy32 129-512 | 32.217 | 31.030 | +1.187 | 8/8 | 0.234 | +0.845 | 0.083 |
| legacy32 response | 31.849 | 30.922 | +0.927 | 8/8 | 0.326 | +0.549 | 0.111 |
| independent32 1-128 | 31.234 | 31.234 | +0.000 | 3/8 | 0.304 | -0.133 | 0.750 |
| independent32 129-256 | 32.328 | 31.499 | +0.829 | 7/8 | 0.526 | +0.642 | 0.056 |
| independent32 257-384 | 32.324 | 31.454 | +0.871 | 7/8 | 0.202 | +0.694 | 0.028 |
| independent32 385-512 | 32.026 | 31.409 | +0.617 | 7/8 | 0.273 | +0.426 | 0.306 |
| independent32 129-512 | 32.226 | 31.454 | +0.772 | 7/8 | 0.264 | +0.587 | 0.083 |
| independent32 response | 31.980 | 31.400 | +0.579 | 7/8 | 0.263 | +0.407 | 0.083 |

legacy32: admission True. Calls 129–512 saved +0.849 and +1.525 ms/token by JVM. Missed timing gates: none. Matched 2052/2052 output captures to stock. Full physical prefix/suffix maps matched within each process: True.
independent32: admission True. Calls 129–512 saved +1.187 and +0.358 ms/token by JVM. Missed timing gates: none. Matched 2052/2052 output captures to stock. Full physical prefix/suffix maps matched within each process: True.

Unadjusted late caller time is the primary endpoint. The A/A comparisons are signed in the same planned orientation as the real pair in each block. Secondary real-minus-sham p-values enumerate the 36 real-first assignments preserving balance in the two process sets. Each check uses complete paired responses as units. Full-scope adoption also requires independent live dispatch receipts, clean-package timing confirmation on both prompts and conformance.

## Fresh clean-package confirmations

legacy32 attempt-1: +0.742 ms/token over calls 129–512, 4/4 wins, 1026 rehashed vectors; accepted True.
independent32 attempt-1: +1.046 ms/token over calls 129–512, 4/4 wins, 1026 rehashed vectors; accepted True.
