# Four real requests on a held-out shared document

One resident Llama 3.1 8B Instruct Q4_K_M checkpoint processed four simultaneous independent questions about a fresh 32,768-token document. Each branch inherited the same 512 physical KV pages across all 32 layers. One branch-specific question and 24 full-vocabulary responses were processed per user. Reusing the Step 21 batched baseline and the Step 22 shared-prefix shader held all other model work constant.

| Synchronous four-user measurement | Batched stock | Shared attention |
|---|---:|---:|
| Median hot time to first returned logits, ms | 1608.40 | 1574.18 |
| Median private prompt ingestion before final prompt token, ms | 1513.01 | 1502.21 |
| p95 interval between subsequent output completions, ms | 93.54 | 72.86 |
| Mean whole four-user response, ms | 3677.59 | 3165.48 |
| Aggregate output positions/s including private questions | 26.10 | 30.33 |
| Aggregate output positions/s after first response | 44.44 | 57.91 |

The timing gate **passed**. The candidate won 6/6 complete response pairs and saved 512.1 ms per four-user response on average. The resident-model cold 32K prefill was 97.51 s (one observation). Hot arrival includes four forks and ingestion of the entire private questions up to completed full-vocabulary readback. The p95 uses 138 call-to-call completion intervals per arm; all users complete together. Both routes execute the same four separate vocabulary projections per batch. This trial measures synchronous teacher forcing and excludes tokenization, sampling and queueing.

| Full-vocabulary comparison | All gates | Same top token | Bit-identical | Max KL |
|---|---:|---:|---:|---:|
| solo-vs-stock | 96/96 | 96/96 | 0/96 | 1.5281e-05 |
| stock-vs-candidate | 96/96 | 96/96 | 0/96 | 1.1537e-05 |
| solo-vs-candidate | 96/96 | 96/96 | 0/96 | 1.5778e-05 |

| Record position | Asked-for word | Question tokens | Solo rank | Batched stock rank | Shared rank |
|---:|---|---:|---:|---:|---:|
| 512 | copper | 30 | 1 | 1 | 1 |
| 8192 | velvet | 28 | 1 | 1 | 1 |
| 17920 | maple | 28 | 1 | 1 | 1 |
| 28672 | silver | 28 | 1 | 1 | 1 |

Each rank uses the result after the final private-question token, before feeding the target word. Four solo stock branches supply independent comparison vectors on the identical token IDs. The shared shader rounds prefix probabilities to FP16 and can change logits. This is a test-only four-request integration on one new prefix.
