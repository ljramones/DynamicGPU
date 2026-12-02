# NNJava and model architecture experiments

**First round.** On the M4 Max, finish the Step 22 follow-up on batching private questions. On a separate machine, run the two released-checkpoint comparisons below. If the Mac is the only device, run them sequentially so research jobs do not affect the NNJava timings. The goal of this packet is to select the next experiment worth a Metal port or training run.

## What the new papers establish

**LoomFormer** gives each token a second, matrix-valued stream. A head can retrieve and combine earlier heads' contributions when it builds its query, key and value. This is a change to information flow across layers. The model still attends across sequence positions. LoomPythia-2.8B and Pythia-2.8B each trained on 300B tokens. Ten-task average accuracy rose from 56.3% to 59.9% zero-shot and from 57.3% to 61.6% five-shot. In the authors' optimized single-stream A800 benchmark the two models decoded at 171 and 198 tok/s, respectively, at the 2.8B scale (Loom, then conventional). The intended payoff is more useful answers per parameter. The main performance risks for NNJava are memory traffic through the second stream and efficient attention with different Q/K and V widths. The released LoomPythia checkpoint has a 2,048-position configuration. [Paper, Tables 2, 9 and 10](https://arxiv.org/pdf/2611.30634) · [Official code and baselines](https://github.com/Caiyun-AI/LoomFormer) · [Checkpoint](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B)

**Mixture-of-Loops Transformer (MoLT)** changes what one loop passes to the next. In the KV-feedback variant a token starts from its embedding and reads prior-loop memory only at strictly earlier positions. This allows one stack traversal per new token because the needed prior states are available in the cache. U-MoLT separates building this memory from reading it for prediction. The hybrid schedule uses parallel prefill before single-traversal continuation. With 700M dense models trained on 400B tokens, average ten-task accuracy was 59.1% versus 56.6% for OLMo3, evaluated with final-loop predictions. The 996.6 versus 1,000.6 ms latency comparison used approximately 113M parameters, a 4,096-token prompt and 64 decode steps. Section 4.4 also compares schedules using the same trained checkpoint: U-MoLT Hybrid-2 reduced 23.430 s to 16.873 s with a −0.012 perplexity change. Exact stabilization in the appendix assumes the same prompt boundary conditions and sufficient unroll depth. Ordinary fixed two-loop predictions can differ. The official code includes the minimal U-MoLT and fused MoLA kernel; the hybrid decoder is listed as pending. [Paper, Tables 4, 6, 7 and Appendix B](https://arxiv.org/pdf/2611.34923) · [Official release status](https://github.com/hustvl/MoLT)

## Experiment 1 · Batch four private questions on the M4 Max

If this run is already underway, use its results. Start from the Step 22 four-question confirmation on a shared 32K prefix. Keep shared-prefix decode, checkpoint, output precision, IDs and vocabulary readback fixed. Compare the four serial private appends with one batched append that preserves each branch's positions, mask and private KV pages. Include warmups, alternate arm order across complete responses, and repeat in a fresh process. Time private ingestion, each user's first returned logits, p95 subsequent intervals and total task time. Run the existing numerical gates, solo comparisons and four retrieval checks. Advance an opt-in route if first-output and whole-response gains reproduce across prompts while passing those checks. Then test uneven suffix lengths and staggered arrivals.

## Experiment 2 · Released checkpoints on a frozen paired probe

`probe.jsonl` contains 32 pairs for direct retrieval and 32 pairs for two-hop lookup. Each pair holds the question and vocabulary fixed and swaps two associations so the correct answer changes. For example, the model must follow parcel → locker → seal color. The four possible answers are equally frequent. Both arms see precisely the same prompt. The score is next-token choice among four colors, not free-form generation. Report item accuracy and the count of pairs on which both answers are correct.

1. Compare **LoomPythia-2.8B** with **EleutherAI/pythia-2.8b**. If available, add the authors' **mHC-Pythia-2.8B** as a second control. Use the same device and precision across arms. This selects a candidate architecture; isolating the effect of dynamic routing itself requires an ablation.
2. Use **armenjeddi/LoopFormer-3block-8iterations** at 2, 4 and 8 passes with a uniform schedule. Compare corrected and spoiled pairs as depth increases. The authors' released vanilla controls can serve as a follow-up. This is a within-checkpoint depth test. Raw accuracy comparisons between LoomPythia and LoopFormer would also reflect different scale and training. [LoopFormer checkpoints](https://huggingface.co/collections/armenjeddi/loopformer)
3. Treat this as a screen. If direct lookup works and a model or deeper budget wins more two-hop pairs than it loses, repeat with new vocabulary, varied prose and a separate held-out task before committing to a backend port. If all arms hit the floor or ceiling, revise the difficulty for a new round and retain the original results. If changes disappear on new material, stop that line of optimization.

### Running the probe

Use the authors' supported PyTorch/Transformers environment and local snapshots with their tokenizer and custom model code. Record the model revisions, package versions, hardware and dtype. The script uses the custom model code in each snapshot. Each completion is checked to be exactly one token in context. Any assertion from the tokenizer or model is a failed run. Example invocations from this directory, with local snapshot paths substituted:

```bash
python run_probe.py /models/pythia-2.8b pythia.jsonl --device cuda --dtype bfloat16
python run_probe.py /models/LoomPythia-2.8B loom.jsonl --device cuda --dtype bfloat16
python probe.py compare pythia.jsonl loom.jsonl
python run_probe.py /models/LoopFormer-3block-8iterations loop2.jsonl --loops 2 --device cuda --dtype bfloat16
python run_probe.py /models/LoopFormer-3block-8iterations loop4.jsonl --loops 4 --device cuda --dtype bfloat16
python run_probe.py /models/LoopFormer-3block-8iterations loop8.jsonl --loops 8 --device cuda --dtype bfloat16
python probe.py compare loop2.jsonl loop8.jsonl
```

The runner also accepts CPU or MPS. Keep the same backend for a paired comparison. Its wall timer includes load and tokenization. For representative inference speed, use a separate warmed run with matched prompt lengths, cached decode, batch size, precision and readback. The packaged runner measures prompt quality only.

## Experiment 3 · MoLT feasibility

Use the released small configuration to establish a reference before investing in full-scale training. Compare a reference unroll with a candidate single-traversal implementation under the same frozen-prompt conditions and at sufficient unroll depth per Appendix B. Check that prior-loop memory at the current position is excluded and that changing future tokens leaves earlier logits invariant. Use fixed two-loop outputs as the quality baseline. With trained weights, measure held-out loss and greedy behavior alongside prefill time, per-token latency and KV bytes, and include the ordinary non-looped baseline. Random weights can validate schedule semantics only. Advance to NNJava if a matched checkpoint shows a quality–latency advantage. Keep this as an implementation study until the hybrid code or an independently checked equivalent is available.

## How the seven papers fit

Model-managed context remains the first document-agent experiment: let each branch summarize and recover private history, then score grounded answers and elapsed time against fixed-threshold compaction. BridgeKV follows if a 1B-only baseline exposes an accuracy gap on work the 8B model can do. SWGDN belongs with bounded-memory training and long-range retrieval tests. FP64 emulation belongs with a concrete double-precision numerical workload. LoopFormer tests how much depth to spend, LoomFormer tests which earlier head outputs are useful, and MoLT tests how much of a loop can be carried forward into the next token.

**Validation of the starter packet.** An independent rule-based reader recovered all 128 labels. Always predicting red gives 32/128 item accuracy and zero complete pairs. Each pair contains the same vocabulary multiset and has different correct answers. Python syntax, argument parsing, the scorer and completeness checks were exercised. Model execution and GPU timings require the actual checkpoints and runtime. SHA-256 of the frozen JSONL is `46e2a7bb60f108a8d500ace03742b7d102e92db7713caf5b5f83a0fee0bfbb96`.
