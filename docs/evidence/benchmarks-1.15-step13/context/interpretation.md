# Reading the two-depth result

Across the eight balanced blocks, fused NNJava delivered 76.1% of llama.cpp throughput at 4K and 79.7% at 32K. The mean extra latency of NNJava over llama.cpp was 5.121 ms/token at 4K and 7.168 ms/token at 32K. The paired gap was 2.047 ms/token wider at 32K. It widened in 8/8 blocks, with differences from +0.606 to +3.120 ms/token.

NNJava paid 13.973 ms/token to go from 4K to 32K. The corresponding cost for llama.cpp was 11.927 ms/token. All eight blocks gave the same direction for the change in the between-engine gap.

In the separate NNJava dispatch profiles, the attention group moved from 3.114 to 15.079 ms/token, a +11.965 ms change. The 32 fused up/gate products perform the same weight reads at either context and moved from 4.815 to 5.642 ms/token (+0.828 ms). The full-vocabulary projection changed by +0.193 ms/token. The fixed-work comparisons help distinguish context scaling from clock or scheduling differences in the profiles. The control and profiled timing ratios in the full report quantify instrumentation effects. Absolute engine-gap attribution requires a corresponding low-overhead native measurement.

For lower 32K latency, use the same occupied prefixes to compare changes to KV reads in the attention decode and combine kernels. Keep the fused up/gate control and judge each change by the 128-token public wall time. For across-engine parity at 4K, first obtain a matched native projection and attention timing with ordinary wall-time controls. The public gap already exists at 4K and both engines slow as the context grows.

All 10 frozen logit comparisons passed, including byte replication against each engine's earlier vectors. The top token agreed at 10 of 10 sampled positions. Worst KL across these positions was 0.000135651 nats. The matched-context fixtures cover one continuation. Precision-policy qualification across prompts uses the separate prefill panel.
