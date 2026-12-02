# Step 22 · Selective page reads on real 32K state

The observation package used the Step 21 Java model and checkpoint, with two extra downloads immediately after the stock decode attention call. These were untimed diagnostics. Each prompt supplied two real decode positions at all 32 layers, 8 KV heads and 32 query heads. The three prompts give 1,536 four-query groups or 6,144 query-head observations. They are correlated observations from one checkpoint.

| Prompt | Adaptive bounded, bytes vs dense | Fixed 25% per head, bytes vs dense | Oracle 25% per head, payload + table vs dense | Max relative L2, dense CPU vs Metal |
|---|---:|---:|---:|---:|
| Original | 1.0158× | 0.3907× | 0.3984× | 0.0385% |
| Independent | 1.0158× | 0.3726× | 0.3779× | 0.0418% |
| Early fact | 1.0158× | 0.3908× | 0.4033× | 0.0360% |

These figures account for FP16 payload, the four query heads’ physical union, a shared page table, and 516 metadata bytes per page/KV head. The oracle is granted dense scores, so its payload ratio excludes metadata and its actual score-generation cost. These are useful-byte estimates. Physical bus transactions, cache hits, metadata construction and elapsed GPU time require a kernel.

| Prompt | Bounded pages read before / after four-head union | Fixed 25% error p95 / worst | Oracle error p95 / worst |
|---|---:|---:|---:|
| Original | 100.00% / 100.00% | 23.84% / 100.27% | 13.36% / 61.91% |
| Independent | 100.00% / 100.00% | 16.92% / 75.38% | 9.88% / 72.42% |
| Early fact | 100.00% / 100.00% | 20.14% / 102.41% | 12.36% / 78.10% |

Relative errors compare the selected-page attention outputs to dense CPU outputs on the union actually loaded for each KV group. The oracle ranks full pages by their exact total softmax mass and always includes the first and latest page. It measures retained mass at its budget with those mandatory pages. Ranking by mass does not necessarily minimize attention-output error.

## Quality and retrieval

All six instrumented public outputs matched their observer-disabled controls bit for bit over 128,256 FP32 logits. On the two previously archived fixtures, the prefix and both selected outputs also matched their frozen full-vocabulary hashes. CPU reconstruction used the on-device FP16 K and V words in logical token order, actual post-RoPE FP16 Q, and the same FP32 attention scale. It accumulated in FP64 and compared each head to the captured FP16 GPU output.

The new fixture placed the single Yarrow-137 codeword at token 128 and asked for it at the end of the 32,768-token prefix. After the cue “is,” stock ranked the expected token “ copper” (ID 24166) **1** of 128,256. Stock top ID was 24166. This tests retrieval by the dense model. The approximate approaches were compared in shadow on captured attention inputs. They did not feed their outputs through later layers or generate new logits.

At the query predicting the gold answer, one dense attention head assigned 95.86% of its softmax probability to the 64-token page containing the fact (layer 13, query head 18). Across all 256 layer/KV groups, the four-query union retained that page in 100.00% of bounded decisions, 65.23% under the fixed budget, and 71.88% under the oracle. Page mass includes every token on the page. It establishes local relevance, not causal responsibility for the chosen word.

## Decision

Keep exact FP16 attention. Check the per-fixture traffic, tolerance and baseline results above against the predeclared gate requiring at least 20% lower estimated bytes on each fixture. The tested summaries use coordinate extrema over fixed chronological pages. RefineKV instead uses clusters and expandable representatives. That design requires its own experiment and numerical contract.

The bound controls omitted mass at 0.5%, which bounds output L2 deviation by 1% of the maximum full value-vector norm in each query head. This is an absolute scale on the attention vector. Whole-model logits and greedy tokens require separate verification. Warmed throughput was outside this screen.

## Reproduction

Build the observer with prepare.py using the pinned source and six jars identified in ready.json. Run capture.py with legacy32, independent32 and retrieval32 under the project GPU lock. The third ledger uses the independent Sherlock Holmes IDs and the checkpoint tokenizer. Analyze each receipt with Python 3.14 and NumPy via offline.py all. Run review.py to produce this report. Each raw receipt hashes the logical FP16 snapshots, observed queries and attention outputs, controls, logits, and physical page map. Its corresponding archive folder is named by fixture.
