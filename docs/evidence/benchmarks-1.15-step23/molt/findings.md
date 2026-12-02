# U-MoLT fixed-prompt recurrence and trained local control

The available release supports a causal correctness test. Its public weight inventory does not contain the separately trained dense-feedback, detached-gradient S-size checkpoint used for the paper’s Table 6. The published configuration reproduces Table 2 method (26), whose placement and training objective differ. The locally trained numerical and timing results below therefore apply to a separate 47,504-parameter model. [Official implementation](https://github.com/hustvl/MoLT/tree/1313b83adf05f666726bf009014f5f50ae345b23) · [Paper, §4.4 and Appendix B](https://arxiv.org/pdf/2611.34923) · [Dated checkpoint inventory](weight-availability.json)

## What single traversal reproduces

Each encoder pass restarts from the token embedding. The feedback key and value bank contains final normalized encoder states at strictly earlier sequence positions. Same-token depth slots come from the current encoder traversal; each decoder layer reads its own projected encoder states up to and including the current position. Sequence and current-depth contributions share one attention normalization at a feedback reader. After hybrid two-loop prefill, the final normalized prompt outputs become the frozen memory and decoder-KV source. Non-feedback layers also keep their current-loop sequence KV from the final prompt pass. Each continuation token then costs one encoder traversal and one decoder traversal.

All 56 equality checks and 16 deliberately different controls passed on the upstream eager PyTorch blocks. The largest absolute discrepancy in the positive checks was 0 (FP64 internals and FP32 public logits). Two seeds covered dense and sparse feedback, batched tokens and all eight suffix offsets after a six-token fixed prompt. For empty-cache recurrence the reference depth was T+1. For a frozen prompt the continuation at offset m matched a parallel suffix unroll at m+2. The wrong-prefix and ordinary two-loop controls diverged as expected. Changing current/future previous-loop memory left the current output invariant; the next token observed the change. [All checks](correctness.csv)

## Local control with trained weights

We trained one byte-level U-MoLT on 163,840 next-byte targets sampled from one disjoint range of the archived Sherlock Holmes text. A single final checkpoint supplied every schedule. All eight fixed holdout windows were unseen byte ranges from the same book. Each used 128 prompt bytes and 896 scored continuation bytes. Inference used eager FP32 on one M4 Max CPU thread, with prefill, 895 cached steps and complete 256-way logits in the timer. Score computation and disk writes were outside the timer. The fixed two-loop baseline used per-loop caches and only the final decoder. Each window received AB and BA for fixed2 and hybrid2, with the opening order balanced across windows. The fixed1 control was measured afterwards.

| Schedule | Mean CE, nats/byte | Byte PPL | Top-byte correct / 7,168 | Mean seconds/window |
|---|---:|---:|---:|---:|
| fixed2 | 2.569714 | 13.06209 | 2,015 | 1.0743 |
| hybrid2 | 2.570849 | 13.07692 | 2,008 | 0.7398 |
| fixed1 | 2.573896 | 13.11683 | 2,002 | 0.6744 |

Hybrid2 changed perplexity by +0.01483 and wall time by -31.1%. It won 16/16 timing pairs, with 46 changed highest-scoring bytes (2 fixed errors corrected, 9 fixed successes lost). The fixed-1 result is a single-pass ablation on the same loop-trained weights. A corpus-frequency unigram scored 23.558 PPL. Timing variation describes this Python CPU implementation. FP32 byte PPL does not transfer numerically to the paper’s large subword vocabulary or H20 kernel timings.

Supervised loss averaged 4.6542 over the first 20 updates and 2.2917 over the final 20. The full local checkpoint hash is `c1238e849b95f93f12db63c79d0e19c41be552f728da5d9b353470f6992df8c1`. An independent NumPy scorer verified all 24 full-logit arrays and 7,168 targets per schedule. [Protocol](protocol.md) · [Per-window scores](scores.csv) · [Paired timings](timings.csv) · [Training trajectory](training.csv)

## Decision

Keep the hybrid schedule as a research implementation. The local test establishes causality and numerical equivalence to the stated deep reference under fixed prompt boundaries. A larger implementation decision still needs the authors’ trained Table 6 weights and evaluation windows, or an independently trained larger checkpoint with representative language and reasoning workloads.

Window-level cross entropy rose in 8/8 held-out windows, with a range of +0.000326 to +0.002135 nats per byte. [Changed top-byte ledger](changed-top-bytes.csv)

## Independently trained ordinary decoder

The ordinary decoder has 47,328 unique weights, 176 fewer than U-MoLT (0.37%). It saw the identical 163,840 training targets in identical minibatches and the same held-out windows. A four-layer causal decoder with one pass scored **13.43432 byte PPL**, against **13.07692** for hybrid U-MoLT and **13.06209** for fixed2. The conventional decoder got 1,899/7,168 targets correct. It took 0.6217 seconds per 128+895-step window in a separate CPU process. Each ordinary cache matched its parallel reference and passed future-token perturbation controls both before and after training. One seed and one book leave architecture rankings uncertain; U-MoLT’s supervised second loop also uses more training compute.

[Matched conventional protocol](plain-protocol.md) · [Per-window ordinary scores](plain/scores.csv) · [Independent training receipt](plain/summary.json)
