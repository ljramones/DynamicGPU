# Step 13 — NNJava precision, kernel selection and matched decode on the M4 Max

**Keep packed prefill as the NNJava default, retain FP16 weight reconstruction as an explicit option, and keep fused Q4_K decode.** The two precision failures reproduced, and the reference engine crosses the same numerical limit against itself when its batch size changes. On the same checkpoint and advancing tokens, fused NNJava delivered **76.1% of llama.cpp throughput at 4K** and **79.7% at 32K**. For lower 32K latency, the first GPU experiment I would run is on attention KV reads.

## Precision and the reference

Both engines processed the pinned Llama 3.1 8B Instruct Q4_K_M checkpoint on the 40-core M4 Max. Across the original three texts, all 135 full-vocabulary vectors repeated Step 12 bit for bit. Packed and direct prefill each passed 43 of 45 native batch-512 checks. On a fourth independently frozen text, both passed 15 of 15. Packed and direct NNJava passed against each other at all 60 positions. The original limit is KL ≤0.01 nats, with additional finite-output, error and ranking checks. The panel deliberately includes close token decisions.

| Full-vocabulary KL, reference listed first | Legal, position 388 | Technical, position 102 |
|---|---:|---:|
| llama.cpp batch 512 vs NNJava packed batch 512 | 0.021741 | 0.011200 |
| llama.cpp batch 512 vs NNJava reconstructed batch 512 | 0.022961 | 0.012339 |
| llama.cpp batch 512 vs llama.cpp one token at a time | 0.023953 | 0.010480 |
| llama.cpp one token at a time vs NNJava packed batch 512 | 0.000069 | 0.000039 |
| NNJava packed batch 512 vs NNJava packed one token at a time | 0.000030 | 0.000030 |

At both positions, only the native batch-512 execution chose a different top token among the four packed/single-row comparisons. The engines used the same token histories and FP16 KV. Batch size changes multiple operations, including native matrix versus matrix-vector kernels. The experiment establishes shape dependence for these examples. It leaves the exact instruction-level cause open and preserves both failures against the declared batch-512 reference.

Three interventions inform the engineering decision.

- Applying the same FP32 normalization and CPU vocabulary projection to both final residuals reproduced the two failures. Giving NNJava the native state for all 512 rows after layer 0 still left both failures. After layer 7 only the technical case passed. After layer 15 both passed, at KL 0.00278 and 0.00449.
- Across four token positions and seven sampled layers, an independent CPU replay reconstructed the GGUF weights and consumed each engine's own inputs. On the FFN up projection, native batch-512 had median relative error of 0.526%, and packed NNJava had 0.0207%. For attention output projection plus residual the values were 0.322% and 0.0207%. These compare individual operators with the checkpoint arithmetic.
- Widening NNJava's residual stream to FP32 left both packed failures and introduced a third on the reconstructed route. Retain the numerical tests and both native batch configurations before considering another change in precision. [Accuracy report and controls](evidence/benchmarks-1.15-step13/accuracy/report.md)

## Selector qualification

On the final product, 678/718 product/backend observations across the five grids met the 1.15× GPU-time gate. Of the eight original misses, 8/8 passed on remeasurement. Of the 44 previously qualified cases, 44/44 retained their selected kernel and 44/44 repeated their paired caller-time gain. The final ledger records 0 changed observations below the predeclared speed threshold. The independently frozen reserve contains 134 observations. The qualified product source is d0b7e03964f1ec63c2770acff44012311dd2ae40. All five integrated conformance profiles passed. [Selector measurements and exact exceptions](evidence/benchmarks-1.15-step13/selector/selector-report.md) · [Profile counts](evidence/benchmarks-1.15-step13/run/product-conformance.csv)

The stock selector exceeded the 1.15× GPU-time budget on 100 of 206 targeted discovery cases. On the separately frozen 166-case holdout it exceeded that budget in 91 cases. The first candidate reduced that to six. All 84 changed Q6_K decisions on that holdout passed the caller-time requirement of at least 5% savings and ten wins in twelve rounds. Four MoltenVK dense batch-four cases won every round, but saved 4.0–4.5%, below the change threshold. A separate MoltenVK dense ordinary-B discovery recheck saved only 1.9%.

On the original 98 observations, the first candidate passed all 98 GPU-time gates, retained all 44 previously qualified improvements, and changed all eight historical misses to SKINNY. Each of the eight beat the former choice in all twelve paired rounds and saved at least 10.1% of caller wall time. These are observed public calls.

On the 718 final observations, all 378 changed choices met the caller-time requirement. All 40 observations above the 1.15× GPU limit kept their previous choice. The local feature branch perf/step13-selector-qualified ends at fa95d50, with a documentation-only clarification after the tested product. [Local branch and source commits](evidence/benchmarks-1.15-step13/run/feature-branch.json)

## Decode with occupied 4K and 32K contexts

| Prefix | NNJava fused | llama.cpp | Extra NNJava latency | Prefix setup NNJava / llama.cpp |
|---|---:|---:|---:|---:|
| 4,096 tokens | 46.76 tok/s | 61.47 tok/s | 5.121 ms/token | 6.07 / 4.96 s |
| 32,768 tokens | 28.28 tok/s | 35.47 tok/s | 7.168 ms/token | 97.46 / 83.24 s |

Each throughput figure includes 1,024 calls, spread across eight counterbalanced 128-token trajectories. The engines advanced the same supplied tokens and returned all 128,256 logits to the host on every call. Both engines reproduced their respective frozen vectors at all ten sampled positions. Prefix setup was timed once per engine and depth, outside decode. The public Java method returns a fresh float array. The native harness copies into a reusable array.

Going from 4K to 32K added **13.973 ms/token for NNJava** and **11.927 ms/token for llama.cpp**. The between-engine gap widened in all eight blocks, by 2.047 ms/token on average. In separately bracketed NNJava profiles, attention grew from 3.114 to 15.079 ms. The fixed-size fused up/gate projections also grew by 0.828 ms. At 32K, profiling increased median wall time by 11.1%, with a maximum of 64.8%. Measure any KV-read optimization against the complete 128-token trajectories. Attributing the between-engine gap to a particular native kernel requires comparable llama.cpp stage controls. [Timings, paired contrasts and profile controls](evidence/benchmarks-1.15-step13/context/report.md)

## Sources and execution

The run used the current NNJava main at 559b2bfa84f354c9bc6b46ad54bad428f11d7e4b. This mixed Q4_K/Q6_K checkpoint runs through the public nnjava-gguf-metal module, whose source matched the Step 12 tree. The new generic inference and training modules have separate entry points. The GPU runtime used for NNJava was 28c8e623b87c52ec95cd45ce33701250a9ac022c, from the Step 12 qualification. All source changes for experiments and evidence were isolated from the user's working trees. The tested model file was 4,920,738,944 bytes, SHA-256 667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29.

The first hardware job began November 28 at 23:59 Toronto time. The initial numerical capture and selector discovery finished shortly after midnight. I submitted the next hardware batch separately. It waited for a sandbox approval until 09:21, leaving roughly nine hours idle despite existing user authorization. Subsequent hardware jobs shared the same exclusive lock. The ordinary sandbox exposed zero Metal adapters during a recorded validation attempt. This interrupted launch measured zero selector cases. [Machine, stage ledger and source inventory](evidence/benchmarks-1.15-step13/run/)

The shareable ZIP contains the reports, per-case summaries, frozen protocols and a SHA-256 manifest. The separate local raw archive retains the original vectors, round timings, failed attempt, logs and source patches. The fixture measures one checkpoint and one continuation for timing on this 40-core M4 Max.
