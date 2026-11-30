# LoomPythia Java reference on M4 Max

The Java research adapter loaded the released 2,775,190,944-parameter BF16 checkpoint through NNJava’s mapped safetensors reader. Java owns the 32-block model graph, immutable reusable prefix state, fork lifetime and validation of the 2,048-token capacity. The linked ATen library supplies generic tensor operations on CPU and MPS, including GPU SDPA with zero-padded values. The comparison uses the authors’ untouched CPU model. This measures a research backend; it does not qualify a native DynamisGPU kernel or a deployed NNJava architecture.

Across CPU and MPS, 98/101 full-vocabulary comparisons and 14/14 captured first-layer arrays passed the frozen numerical gates. Each output contains all 50,304 logits. The tests cover first-token strict exclusion, two chunks ending at the same prefix, changed and unchanged forks, full prefill and positions 2,047 and 2,048 (one-based), and refusing an append past the limit. [Per-vector checks](score/logits.csv) · [Per-layer checks](score/layer.csv) · [Reference calibration](calibrate-mps/gates.json)

| Device | Vectors passing | Highest max absolute error | Highest relative L2 error | Top token agreed | Identical vectors |
|---|---:|---:|---:|---:|---:|
| cpu | 36/39 | 0.1382 | 0.0045 | 39/39 | 29/39 |
| mps | 62/62 | 0.1733 | 0.0068 | 62/62 | 25/62 |

### Which differences follow the execution schedule

| Java and author, matching the backend and input chunk boundaries | Complete vectors within gate | Bit-identical | Worst max absolute error |
|---|---:|---:|---:|
| cpu | 22/22 | 22/22 | 0.000000 |
| mps | 17/17 | 17/17 | 0.000000 |

The authors’ own CPU full-prefix and chunked projections differed by 0.13822 in the final logit vector at position 2,048. The predeclared CPU maximum was 0.10. This calibration used short inputs. Keep the bound and distinguish matching schedules from switching schedules.

| Original full-vector gate misses | Case and zero-based anchor row | Max absolute | Relative L2 | Top token matched |
|---|---|---:|---:|---|
| cpu | author-parent_after_fork, 0 | 0.11837 | 0.00402 | True |
| cpu | author-long-resume, 5 | 0.13822 | 0.00453 | True |
| cpu | java-incremental-vs-full, 5 | 0.13822 | 0.00453 | True |

Explicitly rebuilding a fresh MPS session from all 2,048 token IDs reproduced 6/6 original Java full-prefix vectors bit for bit. The diagnostic rebuild took 1742.0 ms against 403.9 ms for a single cached append on this trajectory. It requires keeping the tokens and using the same full-prefix and output geometry.

The qualification tracks distinct storage owned by live Java tensor handles. Views and fork aliases count once. Cache includes both complete old and uncommitted new session allocations during a transactional append. Scratch storage inside an ATen kernel and memory reserved by the Metal driver are separate. Both final live counts reached zero. Peaks in different columns can occur at different times.

| Device | Peak cache allocations (MiB) | Peak non-cache workspace (MiB) | Peak combined, excluding weights (MiB) |
|---|---:|---:|---:|
| cpu | 2160.6 | 1059.8 | 2652.1 |
| mps | 2160.6 | 1059.8 | 2652.1 |

The largest legal cache contains 720 MiB of BF16 key/value payload plus 320 KiB of previous-position matrix records per sequence. Java stores a compact copy of each previous matrix. Forks retain existing immutable tensors. Append constructs a new concatenated KV allocation, so temporary memory can exceed the logical cache size. Device and driver memory sampled after readbacks and layer groups describe observed residency. Whole-process maximum resident size is saved with each timing log.

| MPS, two fresh processes per arm | Prompt | First logits, mean ms | Advancing ms/token | Advancing tok/s |
|---|---:|---:|---:|---:|
| Ordinary Pythia + matched FP32 head | 128 | 80.4 | 29.98 | 33.36 |
| Ordinary Pythia + matched FP32 head | 2040 | 1299.0 | 40.07 | 24.96 |
| Author Loom + MPS width adaptation | 128 | 167.7 | 117.14 | 8.54 |
| Author Loom + MPS width adaptation | 2040 | 1862.2 | 135.89 | 7.36 |
| Java Loom + ATen | 128 | 182.1 | 116.27 | 8.60 |
| Java Loom + ATen | 2040 | 1843.2 | 123.52 | 8.10 |

The author cache was also inspected after synchronized readback. Backing sizes use distinct storage identities across all 32 layers. Java explicitly copies the 64 × 80 previous-position matrix before discarding the prefix matrix.

| Occupied author cache length | Previous matrix logical MiB | Previous matrix backing MiB | KV backing MiB |
|---:|---:|---:|---:|
| 2040 | 0.312 | 637.500 | 717.188 |
| 2041 | 0.312 | 0.312 | 717.539 |
| 2048 | 0.312 | 0.312 | 720.000 |

Timings use the same token IDs, M4 accelerator, BF16 weights and complete FP32 vocabulary readbacks. Each resident process receives the same three-token untimed warmup. The 128-token trajectory includes 16 advancing calls and the 2,040-token trajectory includes eight. Order reverses across two sets. These short windows describe the reference implementations rather than production throughput. The separate Java stage diagnostics synchronized between operations in two representative blocks; they identify expensive categories, and cannot predict whole-trajectory speedups.

| Diagnostic group, mean of layers 0/16 in two JVMs | 128-token prefill, ms/layer | One-token append, ms/layer |
|---|---:|---:|
| matrix_shift_and_four_reads | 4.964 | 3.713 |
| rotary_and_cache_update | 2.430 | 2.070 |
| strict_attention_and_matrix_skip | 0.607 | 0.513 |
| output_projection_and_norm | 0.893 | 0.266 |
| attention_and_ffn_matrix_writes | 1.486 | 0.713 |
| vector_ffn | 1.160 | 0.378 |

[Numerical and timing protocol](source/protocol.md) · [Checkpoint and reference code](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B/tree/be28d5dc2f8754bca698e0685fb560b4b07bd53d)

The first Python oracle attempt failed during import because a research script shadowed the Python profile module. No checkpoint inference was measured. The dependent attempts had no fixture. The script was renamed, the import was checked from the original working directory, and the stages were rerun. Earlier logs are archived.

The opening timing set overlapped a short CPU Maven verification. Its six process ledgers are preserved under earlier-attempts/timing/attempt-1. The timing and residency tables above use the quiet second set.
