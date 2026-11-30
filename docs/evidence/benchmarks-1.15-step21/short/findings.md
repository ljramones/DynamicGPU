# Step 21 · 4K caller timings

Each 4K trajectory contains 128 continuous teacher-forced decode calls starting at 4,096 occupied tokens on the 40-core M4 Max. Both engines returned all 128,256 vocabulary logits.

## exact4

| Occupied prefix | Stock tok/s | Candidate tok/s | llama.cpp tok/s | ms/token saved | Pairs won |
|---|---:|---:|---:|---:|---:|
| 4096 | 61.63 | 61.85 | 74.92 | +0.057 | 7/8 |

The 4K gate passed. The verifier rehashed 774 full-vocabulary vectors. There were 0 frozen-vector mismatches and 0 cross-engine agreement failures. Ordered physical prefix and suffix page lists matched across paired routes: True.

At 4K this is +7.4 ms per complete response, with paired savings ranging from -0.006 to +0.111 ms/token. Calls 2–64 saved +0.065 ms/token and calls 65–128 saved +0.048. Means by fresh process set were +0.042 and +0.073 ms/token.

## mixed-both

| Occupied prefix | Stock tok/s | Candidate tok/s | llama.cpp tok/s | ms/token saved | Pairs won |
|---|---:|---:|---:|---:|---:|
| 4096 | 51.11 | 51.56 | 59.08 | +0.170 | 3/4 |
| 32768 | 31.32 | 31.21 | 34.86 | -0.113 | 2/4 |

The 4K gate passed. The verifier rehashed 774 full-vocabulary vectors. There were 0 frozen-vector mismatches and 0 cross-engine agreement failures. Ordered physical prefix and suffix page lists matched across paired routes: True.

At 4K this is +21.8 ms per complete response, with paired savings ranging from -0.214 to +0.648 ms/token. Calls 2–64 saved +0.267 ms/token and calls 65–128 saved +0.067. Means by fresh process set were +0.170 ms/token.
