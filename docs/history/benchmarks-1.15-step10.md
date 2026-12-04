# Step 10 — integrated KV lifetime fix and real-checkpoint results

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamicGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

DynamisGPU's local `perf/1.15` integrates the KV copy-on-write fix and its native regression at `f379e1e`. All five full conformance profiles passed on that revision. The lifetime test preserved all four copied pages (512 bytes) and released all four backing pools before closing the device on native Metal, MoltenVK and lavapipe. Checked replay remains experimental. [Conformance by device](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step10/conformance/conformance.csv) · [Commands and captured logs](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step10/conformance/manifest.jsonl)

The NNJava checkpoint-specific experiment lives on the local NeuralNetworks branch `perf/real-checkpoint-step10`, report commit `d870fb5`, at `step10/report.md`. It runs the 32 distinct GGUF layers and Q6_K vocabulary head through ordinary checked Metal, consuming the same token IDs and returning the same output positions as llama.cpp. FP16 KV, FP32 logits and full caller copies are part of both sides. The final matched run on the 40-core M4 Max gave:

| Workload | NNJava | llama.cpp |
|---|---:|---:|
| 512-token prefill, explicit FP16 reconstruction | 700.26 tok/s | 764.72 tok/s |
| 128 advancing tokens, 4,096-token starting depth | 47.22 tok/s | 75.84 tok/s |

Both NNJava configurations passed all nine frozen full-logit checks against llama.cpp, including matching the top token and top-ten set at each position. In a separate four-pair within-NNJava comparison, the explicit 512-row prefill route improved throughput 2.46× (303.15 → 745.62 tok/s). It needs up to 112 MiB of reusable scratch, checks FP16 range, and rounds reconstructed weights to FP16. The ordinary packed route remains the default. The real-model decode trace times Q4_K layer projections at 11.74 ms/token, Q6_K layer projections at 2.85 ms, attention/KV at 3.36 ms and the vocabulary projection at 1.09 ms. Dispatch timings overlap.

This is a warmed four-pair checkpoint comparison, with one sequence of teacher-forced text. NNJava's general backend adapter and its production model API are separate from this experimental runner. The next decode investigation is Q4_K layer projections, with the same model-level logit and timing gates. The NNJava branch and review archive include the raw outputs, per-token timings, scorers and reproduction instructions.
