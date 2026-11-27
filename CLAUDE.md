# CLAUDE.md

@AGENTS.md

## 1.15 performance branch

Step 9 measures Metal submit and completion separately, compares reusable RoPE status buffers, and checks moving replay across a KV page. Keep ordinary checked encoding and the narrowed Q6K selector. Checked replay remains a harness experiment. The report also documents a separate fix for KV pages copied after fork. [Step 9 decisions](docs/benchmarks-1.15-step9.md) · [Reproduction and raw rounds](docs/evidence/benchmarks-1.15-step9/README.md)

Step 8 validates two M4 Max Q6K AUTO cutoffs for 14–16-row products. Use `algorithm(shape, weights)` to query the selected fixed-order kernel. The four-batch extension failed independent validation. The same run measures ordinary Metal submission during fixed-4K decode and shows how to compare replay while preserving all 64 RoPE error reports. The checked replay harness is experimental. [Step 8 decisions and remaining work](docs/benchmarks-1.15-step8.md) · [Raw rounds and reproduction](docs/evidence/benchmarks-1.15-step8/README.md)

## 1.14.1 handoff

NNJava can use fused attention for padded batches by passing GPU-resident valid key lengths to both
forward and backward. The group size counts query heads per length. The example covers grouped-query
attention, empty rows and the causal offset. [Adapter example](docs/primitives.md#valid-key-lengths-1141) · [Release notes](docs/releases/1.14.1.md)

The cache still stores FP16. The long-context benchmark and CPU codec comparison are included for
reproduction. Revisit four-bit values with captured model activations and a quality target. [Measurements and decision](docs/paged-kv-study.md)

The remaining NNJava kernel requests are tracked in the [roadmap](docs/roadmap.md).
