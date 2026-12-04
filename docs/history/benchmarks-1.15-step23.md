# Step 23 · Batched private questions and the first architecture experiments

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamicGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

Advance the four-user packed append to NNJava integration. It saved 0.44–0.56 seconds to first logits on two 32K documents and preserved all 192 checked vocabulary vectors bit for bit. LoomPythia earned the first architecture prototype with 29/32 and 22/24 complete two-hop pairs. LoopFormer’s pass count helped on easier inputs. The causal MoLT schedule worked on a small locally trained model and still needs representative trained weights for a larger inference decision.

## Private questions on an occupied 32K cache

Four request branches share one resident Llama 3.1 8B Instruct Q4_K_M on the 40-core M4 Max. Stock encodes the private questions in four sequential appends. The candidate packs their activation rows into one checked submission, tracks positions separately, and attends to each branch through its own causal page table. Both arms then run exactly the same shared-prefix decoder and return full FP32 vocabulary scores for 24 teacher-forced positions per branch. The first four output arrays become available together. Times below are measured from request admission.

| Independent JVM and questions | Private rows | First logits, serial → packed (median) | Complete group, serial → packed (mean) | Faster first / complete pairs |
|---|---:|---:|---:|---:|
| Book and four records | 110 | 1840 → 1297 ms | 3673 → 3117 ms | 6/6 · 6/6 |
| Field register, unequal questions | 165 | 2209 → 1711 ms | 3942 → 3560 ms | 6/6 · 5/6 |

Question ingestion used four checked submissions in the serial arm and one in the packed arm. The second fixture had question lengths of 18, 32, 47, and 72 tokens, including the final token consumed by decode. The timing and accuracy gates were frozen before running either fixture. The first book-prompt run overlapped checkpoint transfer and hashing. A fresh, quiet repeat supplies its headline. The original attempt is retained.

| Fixture | Serial vs packed full-logit gate | Bit-identical positions | Top token matches | Packed retrieves gold at rank 1 | Isolation checks |
|---|---:|---:|---:|---:|---:|
| Book | 96/96 | 96/96 | 96/96 | 4/4 | 224/224 |
| Field register | 96/96 | 96/96 | 96/96 | 3/4 | 334/334 |

For the fixed 0/50/100/150 ms arrival pattern, the first user's median first-logit time was 2041 ms serial and 1614 ms packed. Whole-group time averaged 3652 and 3265 ms. The serial arm could start work at the first arrival. The packed arm waited for the fourth. All four results were delivered together in both arms. A streaming service that independently releases replies needs its own queueing measurement.

Advance packed ingestion to a guarded NNJava multi-session route. On the two simultaneous fixtures, mean time to first logits fell by 556 and 438 ms. GPU execution accounted for about 99% of the ingestion saving in each. Both routes retrieved seven of the eight requested codewords at rank one. The remaining codeword ranked 20th even with a single user. A product implementation should preserve each caller’s precision policy, including when the total across independently short questions reaches the 512-row reconstruction threshold. Measure per-user delivery under ordinary queue traffic before setting a batching deadline. [Private-question report and source](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/private/findings.md)

## Current released-checkpoint evidence

All models scored the same 128 frozen prompts on PyTorch MPS. A pair counts only when both counterfactual variants are correct. Each item requires choosing one of four single-token answers. Ordinary Pythia, LoomPythia and mHC-Pythia were separately trained. The LoopFormer rows reuse one state dictionary and vary only the number of uniform passes. The experiment measures output quality. Latency comparisons require a separate advancing-decode benchmark.

### Frozen locker and parcel probe

| Checkpoint | Direct items | Direct complete pairs | Two-hop items | Two-hop complete pairs |
|---|---:|---:|---:|---:|
| pythia | 55/64 | 24/32 | 19/64 | 0/32 |
| loom | 64/64 | 32/32 | 61/64 | 29/32 |
| mhc | 60/64 | 29/32 | 19/64 | 2/32 |
| loop2 | 16/64 | 0/32 | 16/64 | 0/32 |
| loop4 | 16/64 | 0/32 | 16/64 | 0/32 |
| loop8 | 16/64 | 0/32 | 16/64 | 0/32 |

[Raw-logit rescoring](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/audit/screen/scores.csv) · [Corrected and spoiled items and pairs](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/audit/screen/contrasts.csv)

### Independent pavilion and visitor probe

| Checkpoint | Direct items | Direct complete pairs | Two-hop items | Two-hop complete pairs |
|---|---:|---:|---:|---:|
| pythia | 34/48 | 15/24 | 22/48 | 5/24 |
| loom | 48/48 | 24/24 | 44/48 | 22/24 |
| mhc | 39/48 | 19/24 | 24/48 | 5/24 |

[Raw-logit rescoring](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/audit/held/scores.csv) · [Corrected and spoiled items and pairs](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/audit/held/contrasts.csv)

After the original LoopFormer result, we froze an easier 64-item fixture to distinguish copying the most recent color from binding a color to one of two named objects. The one-hop task needs one literal lookup. The trial uses the same trained checkpoint and four candidate colors.

### LoopFormer difficulty calibration

| Uniform passes | Repetition items | Repetition complete pairs | One-hop items | One-hop complete pairs |
|---|---:|---:|---:|---:|
| loop2 | 12/32 | 2/16 | 8/32 | 0/16 |
| loop4 | 30/32 | 15/16 | 21/32 | 7/16 |
| loop8 | 31/32 | 15/16 | 18/32 | 6/16 |

[Raw-logit rescoring](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/audit/graded/scores.csv) · [Corrected and spoiled items and pairs](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/audit/graded/contrasts.csv)

The original packet’s independent oracle recovered every label. A constant color scored 32/128 items and no complete pair. The additional signed two-gold contrast in the audit measures whether swapping facts moved their relative logits in the correct direction. It cannot recover credit for an incorrect answer. A different architecture score may reflect differences in training. [Pinned snapshots, environment, scored predictions and model comparisons](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/architectures/findings.md)

### Which architecture to pursue

On the original two-hop probe, Loom completed 29/32 counterfactual pairs, ordinary Pythia 0/32, and parameter-matched mHC 2/32. Relative to mHC, Loom corrected 27 complete pairs and spoiled 0. The correct answer was Loom’s highest-scoring token over its entire vocabulary on 33/64 individual questions.

On the independent two-hop probe, Loom completed 22/24 counterfactual pairs, ordinary Pythia 5/24, and parameter-matched mHC 5/24. Relative to mHC, Loom corrected 17 complete pairs and spoiled 0. The correct answer was Loom’s highest-scoring token over its entire vocabulary on 43/48 individual questions.

The initial Loom MPS attempt produced no scored example. The observed PyTorch attention path returned 100 output channels for 80-channel values. The adapter zero-pads the values and retains the original 80 output channels. The authors’ untouched CPU forward chose the same answer on 16/16 actual checkpoint prompts across the two fixtures. The largest four-choice logit difference on these anchors was 0.0990. The rectangular attention operator also passed comparisons with FP64 on four synthetic tensor sizes.

Loom earns a reference inference prototype in NNJava. Start with one layer’s matrix-state read/write, then compare cached incremental logits to the full-prefix reference. The released 2.8B configuration uses 64 slots of width 80, 32 layers and a configured context length of 2,048. At BF16 the previous-position matrices alone have a logical size of 320 KiB per sequence across the layers. Measure resident cache bytes, prefill latency and advancing decode latency on identical prompts before committing to custom GPU kernels. Longer contexts and unconstrained answer quality need separate evidence. [Released reference implementation](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B) · [LoomFormer paper](https://arxiv.org/abs/2611.30634)

On the original tasks LoopFormer chose red in all 128 cases at every pass count. On the easier literal-binding task, two → four passes corrected 13 individual answers and spoiled none. Four → eight corrected two and spoiled five. A future adaptive-depth experiment should keep both counts and use tasks the checkpoint can sometimes solve. This 278M model tests the effect of depth within one trained checkpoint. Absolute comparisons to the 2.8B models also change parameter count and training. [Released LoopFormer checkpoint](https://huggingface.co/armenjeddi/LoopFormer-3block-8iterations)

## MoLT schedule semantics and trained control

The minimal U-MoLT code is public. The authors’ Table 6 trained state dictionary was unavailable from the checked upstream sources. The test below uses an explicitly separate, locally trained byte model. It tests the feedback schedule and a small training workload. The published large-model accuracy and H20 latency remain paper results.

| Same frozen local U-MoLT weights | Mean held-out byte loss | Byte perplexity | Correct next bytes | Mean full-window CPU seconds |
|---|---:|---:|---:|---:|
| fixed2 | 2.5697 | 13.0621 | 2015/7168 | 1.074 |
| hybrid2 | 2.5708 | 13.0769 | 2008/7168 | 0.740 |
| fixed1 | 2.5739 | 13.1168 | 2002/7168 | 0.674 |

The hybrid schedule saved 31.1% of mean timed CPU work in a complete window and won 16/16 paired wall-time comparisons. Its top prediction changed on 46 bytes, correcting 2 errors and spoiling 9 correct predictions. The causal tests included perturbations at the current and future position, same-boundary reference unrolls deep enough to stabilize the suffix, and comparisons against fixed-1 and fixed-2 executions. The locally trained control used 47,504 parameters, 320 updates, and eight disjoint held-out windows. Its PPL is per byte. [Implementation, causal checks, source availability and training evidence](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/molt/findings.md)

The separately trained conventional causal decoder had 47,328 unique parameters, received the same 163,840 training targets and evaluated the same 7,168 held-out bytes. Its byte perplexity was 13.4343, with 1,899 correct next bytes and 0.622 s/window in its own CPU process. The comparison matches data, updates and nearly matches parameter count. Training compute differs. The ordinary decoder was faster than hybrid on this implementation. The U-MoLT schedules scored lower perplexity than the ordinary control.

## Scope of the decision

The M4 benchmark changes only a research adapter. The production integration and its API qualification remain future work. The architecture timings in this study apply only to the specified local control. The raw captures and weights remain on the machine. The small review ZIP contains the inputs, executable harness sources, compact timing and quality evidence, and checksums. [Run plan](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/campaign/plan.md) · [Shared lock receipt](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-1.15-step23/campaign/lock.json)
