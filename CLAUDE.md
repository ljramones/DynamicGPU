# CLAUDE.md

@AGENTS.md

## 1.15 performance branch

The KV copy-on-write lifetime correction is integrated and requalified at `f379e1e`. The NNJava real-checkpoint experiment reached 700 tok/s prefill and 47.2 tok/s advancing decode on the 40-core M4 Max with its explicit prefill precision option. The measured residual gap is in decode. Refer to the Step 10 report for the paired llama.cpp results, accuracy gates and local NNJava branch. [Step 10](docs/history/benchmarks-1.15-step10.md)

Step 8 validates two M4 Max Q6K AUTO cutoffs for 14–16-row products. Use `algorithm(shape, weights)` to query the selected fixed-order kernel. The four-batch extension failed independent validation. The same run measures ordinary Metal submission during fixed-4K decode and shows how to compare replay while preserving all 64 RoPE error reports. The checked replay harness is experimental. [Step 8 decisions and remaining work](docs/history/benchmarks-1.15-step8.md) · [Raw rounds and reproduction](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step8/README.md)

## 1.14.1 handoff

NNJava can use fused attention for padded batches by passing GPU-resident valid key lengths to both
forward and backward. The group size counts query heads per length. The example covers grouped-query
attention, empty rows and the causal offset. [Adapter example](https://github.com/ljramones/NNJava/blob/main/docs/primitives.md#valid-key-lengths-1141) · [Release notes](docs/releases/1.14.1.md)

The cache still stores FP16. The long-context benchmark and CPU codec comparison are included for
reproduction. Revisit four-bit values with captured model activations and a quality target. [Measurements and decision](docs/paged-kv-study.md)

The remaining NNJava kernel requests are tracked in the [roadmap](docs/roadmap.md).

## Archived benchmark evidence

The 1.15 step reports live in [benchmark history](docs/history/). To run commands that read `docs/evidence/`, verify the ZIP against `SHA256SUMS` and extract it at the repository root. [Evidence release](https://github.com/ljramones/DynamicGPU/releases/tag/evidence-1.15)
