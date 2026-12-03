# Step 19 · Complete-model trials

The two candidate packages were evaluated separately on the 40-core M4 Max, using complete 128-call continuations with full-vocabulary readback. Stock is the combined Step 18 down/K/V/batched-RoPE package. The two 32K passages have different continuations. The tested dispatch window covers 32,769–32,896 visible keys as each call appends one input to its occupied prefix. All output vectors used frozen teacher-forced token IDs.

## Whole-response throughput

| Fixture | Arm | ms/token | tok/s | 128 calls, s | Share of native | Saving to 90%, ms/token |
| --- | --- | --- | --- | --- | --- | --- |
| Original 32K | stock | 31.926 | 31.32 | 4.086 | 87.2% | +1.005 |
| Original 32K | exact | 30.771 | 32.50 | 3.939 | 90.4% | -0.149 |
| Original 32K | wide | 32.037 | 31.21 | 4.101 | 86.9% | +1.117 |
| Original 32K | native | 27.828 | 35.93 | 3.562 | 100.0% | — |
| Independent 32K | stock | 32.705 | 30.58 | 4.186 | 85.8% | +1.535 |
| Independent 32K | exact | 31.452 | 31.79 | 4.026 | 89.2% | +0.283 |
| Independent 32K | wide | 32.071 | 31.18 | 4.105 | 87.5% | +0.902 |
| Independent 32K | native | 28.052 | 35.65 | 3.591 | 100.0% | — |
| Original 4K | stock | 16.359 | 61.13 | 2.094 | 78.4% | +2.108 |
| Original 4K | exact | 16.388 | 61.02 | 2.098 | 78.3% | +2.137 |
| Original 4K | wide | 16.206 | 61.71 | 2.074 | 79.1% | +1.954 |
| Original 4K | native | 12.826 | 77.97 | 1.642 | 100.0% | — |
| Same graph, original 32K | stock | 32.101 | 31.15 | 4.109 | — | — |
| Same graph, original 32K | exact | 31.386 | 31.86 | 4.017 | — | — |
| Same graph, original 32K | wide | 32.230 | 31.03 | 4.125 | — | — |

## Paired changes versus stock

| Fixture | Candidate | Mean ms saved/token | Strict wins | Fresh sets, ms saved | Stock-first / candidate-first | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| Original 32K | exact | +1.154 | 8/8 | +0.895 / +1.413 | +1.325 / +0.984 | Pass |
| Original 32K | wide | -0.112 | 3/8 | -0.360 / +0.136 | +0.219 / -0.443 | Miss |
| Independent 32K | exact | +1.252 | 8/8 | +1.590 / +0.914 | +1.696 / +0.808 | Pass |
| Independent 32K | wide | +0.633 | 7/8 | +0.860 / +0.407 | +0.749 / +0.518 | Pass |
| Original 4K | exact | -0.030 | 5/8 | -0.103 / +0.044 | -0.002 / -0.057 | Pass |
| Original 4K | wide | +0.153 | 7/8 | +0.197 / +0.109 | +0.190 / +0.116 | Pass |
| Same graph, original 32K | exact | +0.715 | 10/12 | +0.791 / +0.639 | +0.267 / +1.163 | Diagnostic |
| Same graph, original 32K | wide | -0.129 | 7/12 | -0.211 / -0.047 | -0.161 / -0.098 | Diagnostic |

## Sensitivity of the paired saving

| Fixture | Arm | Median ms/token | Mean omitting largest gain | Calls 2–64, ms/token | Calls 65–128, ms/token |
| --- | --- | --- | --- | --- | --- |
| Original 32K | exact | +1.163 | +1.054 | +1.066 | +1.238 |
| Original 32K | wide | -0.111 | -0.317 | -0.155 | -0.061 |
| Independent 32K | exact | +0.893 | +0.841 | +1.446 | +1.066 |
| Independent 32K | wide | +0.433 | +0.373 | +0.651 | +0.621 |

The column omitting the largest gain is a sensitivity calculation. All eight paired responses contributed to the frozen decision.

## Full-logit agreement

| Fixture | Arm | Identical to stock /129 | External gate /129 | Top-1 agrees /129 | Worst native KL, nats | Mean next-token ΔNLL |
| --- | --- | --- | --- | --- | --- | --- |
| Original 32K | stock | 129 | 129 | 129 | 0.000011 | -0.000004 |
| Original 32K | exact | 129 | 129 | 129 | 0.000011 | -0.000004 |
| Original 32K | wide | 1 | 129 | 129 | 0.000010 | -0.000004 |
| Independent 32K | stock | 129 | 129 | 129 | 0.000580 | -0.001596 |
| Independent 32K | exact | 129 | 129 | 129 | 0.000580 | -0.001596 |
| Independent 32K | wide | 1 | 129 | 129 | 0.000382 | -0.001511 |
| Original 4K | stock | 129 | 129 | 129 | 0.000633 | +0.000367 |
| Original 4K | exact | 129 | 129 | 129 | 0.000633 | +0.000367 |
| Original 4K | wide | 129 | 129 | 129 | 0.000633 | +0.000367 |
| Same graph, original 32K | stock | 129 | 129 | 129 | 0.000011 | -0.000004 |
| Same graph, original 32K | exact | 129 | 129 | 129 | 0.000011 | -0.000004 |
| Same graph, original 32K | wide | 1 | 129 | 129 | 0.000010 | -0.000004 |

Across each scope the second process set also checked every captured vector for bitwise repeatability. The agreement tables list the exact failing comparisons, logits with near ties, top-ten overlap and changes in actual next-token log probability. Every tested comparison used 128,256 entries, with no next-input target following the final capture.

## Effect of regrouping on NNJava logits

| Fixture | Wide and stock top-1 agreement /129 | Worst KL, nats | Worst logit RMS | Mean next-token ΔNLL | Largest absolute next-token ΔNLL |
| --- | --- | --- | --- | --- | --- |
| Original 32K | 129 | 0.00000009 | 0.008338 | -0.000000 | 0.000014 |
| Independent 32K | 129 | 0.00002971 | 0.022858 | +0.000084 | 0.009667 |

## Independent passage

| Arm | Native margin ≤0.10 | Top-1 agreement | Full precision gate passed |
| --- | --- | --- | --- |
| stock | 3 | 3 | 3 |
| exact | 3 | 3 | 3 |
| wide | 3 | 3 | 3 |

The independent text is a passage from The Adventures of Sherlock Holmes. Its longest exact continuation match in the preceding prefix spans five tokens. The capture includes the prefix endpoint and each advancing position. The native next-token margin and reference NLL use the vector after position p to score input ID p+1.

The same-graph and ordinary packaged captures reproduced all 129 positions for each route on the original 32K fixture.

## Candidate decisions

| Candidate | Original 32K | Independent 32K | 4K control | Numerics | Complete-model decision |
| --- | --- | --- | --- | --- | --- |
| exact | Pass | Pass | Pass | Pass | Pass |
| wide | Miss | Pass | Pass | Pass | Miss |

The same-graph diagnostic uses both fresh JVMs and all six three-arm slot permutations per set. One session retains all weights, pages and the occupied prefix across its route changes. The ordinary public comparisons use independent processes because the two executable primitive JARs differ. Each timing arm receives an immediately preceding 128-call untimed warm response. Sampling and hashing run outside the timed requests.
