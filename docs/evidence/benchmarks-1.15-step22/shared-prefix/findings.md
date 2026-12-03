# Shared-prefix attention on the M4 Max

The prototype runs four document-sharing queries through the packaged Metal matrix attention shader, reading one shared KV allocation per layer. The baseline is the public FP16 batched decode. The candidate transposes the 32 KiB of queries, writes 64 KiB of FP32 normalized prefix outputs and 512 bytes of log-sum-exp, and merges the private suffix on GPU. All these operations count in wall time. There is no KV copy or prefix repacking. Standard split workspaces are allocated by each existing attention implementation.

| Requests / prefix | Seed | Stock GPU / selected GPU (ms) | Stock wall / selected wall (ms) | Median paired wall saving | Faster pairs | Stock / selected p95 batch delay (ms) | Stock / selected query outputs/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| single (1) | 1 | 1.170 / 1.105 | 1.603 / 1.532 | +4.2% | 8/12 | 2.330 / 2.502 | 624 / 653 |
| shared (4) | 1 | 2.332 / 1.247 | 2.737 / 1.725 | +32.1% | 12/12 | 5.146 / 2.453 | 1461 / 2319 |
| unrelated (4) | 1 | 1.827 / 1.751 | 2.197 / 2.111 | +2.8% | 7/12 | 2.664 / 2.404 | 1821 / 1895 |
| unrelated (4) | 2 | 1.621 / 1.671 | 1.928 / 2.017 | -2.9% | 2/12 | 2.058 / 2.636 | 2075 / 1983 |
| shared (4) | 2 | 2.306 / 1.298 | 2.749 / 1.805 | +34.0% | 12/12 | 3.020 / 2.143 | 1455 / 2216 |
| single (1) | 2 | 1.232 / 1.225 | 1.650 / 1.620 | +1.7% | 7/12 | 2.400 / 2.234 | 606 / 617 |

The predetermined primitive timing gate **passed**. It required a median paired wall saving of at least 5% and wins in at least ten of twelve rounds on each shared fixture. Both switch settings execute stock for one sequence and for unrelated prompts, where the timing differences quantify run variation. Seed one used linear pages, seed two used a shuffled physical page allocator.

Both physical layers and every FP16 output of both arms were checked against independent double-precision softmax. All 294,912 scalar checks passed. Maximum absolute error across all checks was 0.000190711. On the shared fixtures the candidate changed 16,686 FP16 output values relative to stock. Matrix flash rounds probabilities to FP16 and the private merge changes reduction order. The matched CPU check covers these seeded inputs, with deliberately high-attention suffix keys and private lengths of 1, 29, 64 and 97 tokens.

Each timing covers one synchronous layer, including Java encode, queue submit and GPU completion. The aggregate rate counts attention query outputs per second. The p95 is nearest-rank for 24 ordinary batch completions per arm and fixture. Time to first token, multi-user request scheduling, end-to-end model throughput and retrieval accuracy need a multi-session checkpoint runner. Reproducible mode and precision-sensitive production deployments should continue to use the existing route.
