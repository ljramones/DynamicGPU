# Matched historical NNJava, current NNJava and llama.cpp decode

All three arms used the same physical Llama 3.1 8B Instruct Q4_K_M, teacher-forced token ledger, 32 distinct layers, occupied cache, ordinary Metal submissions and full FP32 vocabulary readback. For each fixture, six complete response triplets followed a frozen permutation schedule. Each measured response followed an untimed response on the same resident arm. Each fixture used one separately resident process per arm.

| Occupied prompt and response | Step 10 tok/s | Step 21 tok/s | llama.cpp tok/s | Step 21 / native | Step 21 gain over Step 10 | Response time saved | Wins vs Step 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 original, 128 calls | 48.93 | 62.01 | 77.85 | 79.7% | 26.7% | 552.1 ms | 6/6 |
| 32,768 original, 512 calls | 27.05 | 30.89 | 34.39 | 89.8% | 14.2% | 2351.6 ms | 6/6 |
| 32,768 independent, 512 calls | 27.08 | 30.46 | 33.78 | 90.2% | 12.5% | 2096.9 ms | 6/6 |

| Occupied prompt | Step 10 ms/token | Step 21 ms/token | Native ms/token | Original gap to native | Remaining gap | Gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 original, 128 calls | 20.439 | 16.126 | 12.846 | 7.593 ms | 3.280 ms | 56.8% |
| 32,768 original, 512 calls | 36.970 | 32.377 | 29.081 | 7.889 ms | 3.296 ms | 58.2% |
| 32,768 independent, 512 calls | 36.926 | 32.830 | 29.607 | 7.318 ms | 3.223 ms | 56.0% |

## Output agreement and exposure

- 4,096 original, 128 calls checked 263 prior runtime hashes with 0 differences. step21 passed 129/129 complete-vector comparisons to fresh native. Its worst KL was 0.000632647 nat. step10 passed 129/129 complete-vector comparisons to fresh native. Its worst KL was 0.000632647 nat.
  Historical and current full outputs matched bit for bit at 129/129 positions.
  Native greedy top-1 equaled 76/128 teacher-supplied next continuation tokens.
- 32,768 original, 512 calls checked 1026 prior runtime hashes with 0 differences. step21 passed 513/513 complete-vector comparisons to fresh native. Its worst KL was 3.10598e-05 nat. step10 passed 513/513 complete-vector comparisons to fresh native. Its worst KL was 3.10598e-05 nat.
  Historical and current full outputs matched bit for bit at 513/513 positions.
  Native greedy top-1 equaled 512/512 teacher-supplied next continuation tokens.
- 32,768 independent, 512 calls checked 1026 prior runtime hashes with 0 differences. step10 passed 513/513 complete-vector comparisons to fresh native. Its worst KL was 0.00101678 nat. step21 passed 513/513 complete-vector comparisons to fresh native. Its worst KL was 0.00101678 nat.
  Historical and current full outputs matched bit for bit at 513/513 positions.
  Native greedy top-1 equaled 268/512 teacher-supplied next continuation tokens.

The historical arm loaded the Step 10 winning duel’s actual model class files, including unchanged historical Metal backend resources, against a new resident-prefix driver. Its single-token operation still copies the full result into a reusable Java float array in the caller timer. The Step 21 arm used the packaged synchronous decode call, while native used pinned llama.cpp revision b1b770d90d94cad9e9ea5b993bdbc383a522fb28. The historical 32K prompts are new measurements of that revision. The original Step 10 headline measured 4K. Six repeated blocks within each process triplet quantify this session only. All model loads and initialization, occupied prefix construction, and logit verification occurred outside the timed responses.

[Frozen protocol](protocol.md) · [Revision and class paths](origins.json) · [Per-window results](recomputed-windows.csv) · [Paired response and window differences](recomputed-pairs.csv) · [Raw logit hashes](raw-sha256.json)
