# NNJava Step 23 review and Step 24 experiment brief

**Decision.** Integrate packed private-question ingestion behind an opt-in NNJava multi-session route. Prototype LoomPythia in a separate research adapter. Keep the selected single-user Llama runtime as the release reference. Step 23 measured multi-session ingestion and short-prompt checkpoint quality. Its results supply no new single-user llama.cpp comparison.

## Measurements that support the decision

| Four branches sharing a resident 32K document | Mean first logits, serial → packed | Mean whole response, serial → packed | First / whole paired wins |
| --- | ---: | ---: | ---: |
| Book, 110 private rows | 1.838 → 1.282 s | 3.673 → 3.117 s | 6/6 · 6/6 |
| Field register, 165 private rows | 2.197 → 1.759 s | 3.942 → 3.560 s | 6/6 · 5/6 |

Ingestion GPU time fell by 551 ms and 448 ms, accounting for roughly 99% of each fixture’s ingestion wall-time saving. The control and candidate used the same subsequent decoder. All 192 serial-versus-packed output hashes matched. Solo, serial and packed placed seven of eight target words first. All three ranked “silk” twentieth. The staggered 0/50/100/150 ms replay saved 427 ms in median time to first logits for the earliest user. Both arms delivered all four outputs together. The second fixture’s p95 interval *after* first output was 79.6 ms serial and 83.5 ms packed. Measure first response and later streaming separately.

| Two-hop complete pairs | Ordinary Pythia | mHC | LoomPythia |
| --- | ---: | ---: | ---: |
| Locker, best of four | 0/32 | 2/32 | 29/32 |
| Locker, unrestricted next token | 0/32 | 2/32 | 12/32 |
| Museum, best of four | 5/24 | 5/24 | 22/24 |
| Museum, unrestricted next token | 2/24 | 5/24 | 21/24 |

Both members of a pair must match the changed fact. On the original two-hop items, the most frequent unrestricted miss from Loom was the word “incorrect” (27/31 misses). On the museum task, its unrestricted pair score remained high in both recorded fact orders (10/12 and 11/12). The original and museum tasks also differ in their vocabulary and sentence endings. The longest scored prompts for the locker and museum Loom runs were 89 and 96 tokens respectively. Quality at long context and correct multi-token answer strings remain open.

Four LoopFormer passes achieved 21/32 on the calibrated one-hop binding task versus 8/32 at two and 18/32 at eight. On the initial probe, every budget chose red in all 128 four-choice items. The 47,504-parameter U-MoLT byte model ran at 0.740 s/window hybrid versus 1.074 s fixed-two, 0.674 s fixed-one and 0.622 s for a separately trained conventional decoder in its own CPU process. Hybrid beat the conventional decoder on byte perplexity (13.077 versus 13.434); fixed-two achieved 13.062. Keep these as depth and schedule research results.

## Commission A · Independently delivered NNJava requests

1. Add an opt-in packed-ingestion route behind the ordinary session API, keeping per-request precision, token positions, KV ownership, cancellation, and existing single-request behavior. A one-token question has no private rows before its final decode token. Test partial shared pages, unrelated prefixes, cancellation before and after packing, and a retry after one branch closes.
2. Exercise aggregate counts of 511, 512 and 513 private rows and mixed precision policies. In the tested graph, 512 total rows can enter FP16 weight reconstruction through the projection selector; 513 exceeds the packed workspace. Select compatible execution modes per caller and split oversized work. Compare each branch with its own ordinary route, recording which projection path actually ran.
3. Replay identical arrival traces with three controls: requests served independently as soon as ready, the existing serial group-release route, and packed ingestion with individually released outputs. Sweep batch size (1, 2, 4) and a few wait deadlines, including zero, on sparse arrivals, bursts, and uneven-length questions. Record arrival, admission, GPU start, first logits ready, first token delivered, later deliveries, and completion per request. Keep tokenization, sampling and readback policy consistent. Compare per-user p50/p95, earliest-arrival latency and aggregate throughput. Repeat primary timings on a quiet device and in a fresh process.
4. Choose a default deadline only where observed throughput and per-user latency support it. A beneficial opt-in batch for co-arriving agents is already a valid outcome if sparse arrivals favor immediate execution.

## Commission B · LoomPythia reference and answer quality

1. Bring up the released 2.8B checkpoint’s one-layer matrix reads, writes and previous-position shift against fixed CPU reference tensors. Test the strict causal mask at position zero, the 100-wide Q/K and 80-wide V attention, and the outputs after prefill, one-token append and chunked append. The MPS workaround padded V and sliced the result back to 80. Its 16 CPU anchor choices agreed at a maximum four-choice logit discrepancy of 0.099. Test full vectors through the NNJava port.
2. Establish full-model teacher-forced parity with the CPU reference, and incremental-versus-full-prefix parity through its configured 2,048 positions. Freeze tolerances using the reference precision and repeatability before scoring. Check first-token and final-position boundaries, resumed decode and fork isolation. Record peak cache/workspace memory, first-logit latency and warmed advancing decode with matched precision, output contract and Pythia control. Profile the costliest operations before selecting a custom kernel.
3. Run the enclosed `loom-cue-order.jsonl` with Loom, ordinary Pythia and mHC. It has 448 prompts: the original 112 two-hop items rendered under two fact orders and two answer cues. Each original item appears verbatim exactly once, flagged by `step23_control`. Keep within-block order and each pair’s facts intact. The source association chain independently resolves to every packaged gold label.
4. Retain the four candidate logits, unrestricted top token and a short greedy continuation (up to eight new tokens). Score best-of-four and unrestricted-first-token complete pairs. Separately score whether the generated text actually asserts the correct answer, allowing grammatical lead-ins and checking negation or ambiguity. Freeze the interpretation before looking at model identity. Report paired gains and losses by wording, fact order and source family. These are 56 source pairs with repeated renderings. Use the source pair as the unit of comparison. Before prioritizing broader model use, confirm on newly authored prose requiring evidence from two passages.

**Execution order.** The integration and Loom reference work can proceed independently. Run their M4 Max timings separately. Keep LoopFormer and MoLT off the integration critical path.

**Review scope.** Verified the supplied ZIP digest and all 319 manifest entries, recalculated time and win counts from the paired response ledgers, compared archived vector hashes, rescored the candidate and unrestricted top choices, and recomputed MoLT time and perplexity. Model and GPU measurements came from the supplied runs. The cue/order fixture was constructed and checked here; model outputs for its new conditions are pending.
