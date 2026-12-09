# DynamisGPU 1.15 step 5: short-prompt routing, sustained throughput, and the 32K decode cost

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

- **Date:** 2026-11-26
- **Branch:** `perf/1.15` at `078ebed`, plus the test-only harness additions listed in §9 (uncommitted while measuring; committed locally afterwards, not pushed). No library
  source changed. Public defaults are unchanged: `QuantizedGemm` AUTO still picks SKINNY up to 16 rows (Q6K up to 13)
  and TILED above.
- **Machine:** Apple M4 Max, macOS 27.0.1, JDK 25.0.4, Maven 3.10.2, on AC power. Backends: Metal, and MoltenVK
  through Vulkan SDK 1.4.341.0.
- **Plan:** [benchmarks-1.15-step5-test-plan.md](benchmarks-1.15-step5-test-plan.md)
- **Data:** [evidence/benchmarks-1.15-step5/](https://github.com/ljramones/DynamisGPU/tree/evidence-1.15/docs/evidence/benchmarks-1.15-step5). The raw XML and Maven logs are in the
  run directories (§10).

Labels: **Measured** means in the evidence; **Derived** means computed from it; **Proposal** is not implemented.

## Answers

1. **Which short prompts benefit from direct unpack (Measured, frozen with a predeclared rule, validated with a second
   seed).** The rule: direct where its median paired wall ratio to the fastest eligible current path is ≤ 0.95 and it
   wins at least 10 of 12 rounds.
   - **Metal.**
     - From **17 tokens**, direct wins on every format for K/V and up/gate: at 17 rows it takes 0.56–0.67× and
       0.72–0.89× the time, and by 128 rows about 0.5×.
     - From 17 tokens it also wins on Q/O and down for Q4K, Q4M/32, Q4M/128 and Q5K (0.86–0.95).
     - For Q4, Q6K and Q8, direct wins on Q/O and down only from 63–64 tokens. At 17–32 the result is inconclusive or
       a loss, at 0.95–1.07.
     - At **16 tokens and below, keep SKINNY.** Direct takes 0.96–2.58× SKINNY's time there, and no case passes the
       rule. The exception is Q6K, whose SKINNY stops at 13 rows: direct wins on Q/O and up/gate at 14–16 rows
       (0.84–0.94).
     - On the 32-layer Q4K stack, the frozen route is direct from 17 tokens. It takes **0.81× the time of quantized
       TILED at 17 tokens**, 0.80× at 31, 0.51× at 128 and 0.48× at 193.
   - **MoltenVK.**
     - For **Q4K, Q4M/32 and Q5K, direct wins from 13–15 tokens.** The thresholds are 13 for up/gate, 14 for Q/O,
       15 for down and 17 for K/V. That includes beating quantized SKINNY at 13–16 rows, by 0.72–0.95×.
     - For Q4M/128, direct starts later: Q/O and up/gate from 15, down from 65.
     - **For Q4 and Q8, only the K/V projections benefit, at 17–66 rows** (0.56–0.88). Every other projection loses
       at every M measured, by 1.05× (m = 2048) up to 2.0×.
     - **Q6K wins in three places:**
       - at 13–16 rows (down from 14);
       - on K/V at 17–66 rows;
       - again from 512 rows, on Q/O, K/V and up/gate (0.88–0.95).
     - On the Q4K stack, the route takes 0.79× the time of quantized TILED at 17 and 31 tokens, 0.76× at 128 and
       0.67× at 193.
     - **At 15 and 16 tokens the route takes 0.85× and 0.79× the time of quantized SKINNY.** At 13 tokens it is
       inconclusive, at 0.96 (§1.6).
     - Decode, at one row, stays SKINNY.
2. **What throughput the Mac sustains (Measured; Metal, synthetic 32-layer Q4K stack, direct prefill, 20 minutes).**
   - Over all 20 minutes: **568 tok/s prefill** and **45.0 tok/s decode**, counted as total tokens over total wall
     time. The workload is a 512-token prefill followed by 32 decodes at a fixed position of 4096.
   - Minutes 3–20 alone: 563 and 44.5 tok/s.
   - Minute 1 was 702 and 54.5 tok/s. The low point was minute 3, at 441 and 38.1. Each minute after that held
     520–590 tok/s prefill and 42–46 tok/s decode.
   - The thermal state was "fair" from minute 1 to the end. Memory stayed at exactly 886.2 MiB used with no growth.
3. **Where the extra milliseconds go at 32K context (Measured; decode at batch one, contexts 4096 and 32768).**
   - Moving from 4K to 32K adds **+9.6 ms per token on Metal** (19.6 → 29.2 ms wall) and **+9.9 ms on MoltenVK**
     (25.5 → 35.4 ms).
   - On both backends the added time is GPU time: +9.95 and +10.2 ms. The host spans did not grow: record changed by
     −0.2 ms and the submit call by −0.1 to +0.02 ms.
   - **On Metal, 9.7 ms of it is `attention.decode`**, which goes from 2.18 to 11.90 ms over 32 layers;
     `attention.combine` adds 0.22 ms. Every other stage is flat; the SKINNY projections are 11.9 and 11.8 ms.
   - MoltenVK's per-dispatch timestamps add up to only 43–56% of its measured GPU time. They cannot attribute the
     increase, so it is reported there as unattributed GPU time.
   - Derived: the FP16 KV read grows from 0.54 to 4.29 GB per token. Metal moves the extra 3.76 GB at about
     390 GB/s, against 546 GB/s nominal. At nominal bandwidth that traffic would take 6.9 ms, so at most about 2.8 ms of
     the 9.7 ms is kernel inefficiency; the rest is the bandwidth floor.

**Largest measured remaining cost per token: decode at 32K, +9.6 to +9.9 ms per token**, nearly all of it KV
attention. The others, in order:
- the host decode overhead: 3.2–3.6 ms of wall time over GPU time per token on Metal and 3.9–4.1 ms on MoltenVK, of
  which record is 1.0–1.2 ms and the submit call 1.7–2.3 ms;
- sustained thermal state: decode p50 rose from 18.3 ms in minute 1 to 22.2 ms over minutes 3–20, +3.9 ms per token;
- at short prompts only, the on-demand unpack: about 55 ms per pass on Metal and 70 ms on MoltenVK. That is
  3.3–4.1 ms per token at 17 tokens, and 0.09–0.16 ms per token at 512.

**Fraction of the resident FP16 control reached (Measured; direct time over resident time, inverted).**

| Tokens | 17 | 31 | 63 | 65 | 127 | 128 | 193 | 512 | 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Metal | 71% | 71% | 73% | 81% | 82% | 79% | 87% | 93% | 98% |
| MoltenVK | 78% | 78% | 80% | 87% | 88% | 88% | 92% | 96% | 99% |

The 63/65/127/512/2048 columns come from the baseline stack; 31/128/193 from the routed stack; 17 from both, which
agree to within 1%. The gap is the unpack, a nearly constant 48–67 ms per pass on Metal and 69–111 ms on MoltenVK.
Resident FP16 weights would need about 13 GiB for a real 8B model's 32 layers, against 3.7 GiB packed.

**Real-model evidence: none.** NNJava has no GGUF reader and no GPU model runner yet, and there is no compatible local
checkpoint (§8). **The comparison NNJava should run first:** Llama-3-8B-class Q4_K_M at batch one against llama.cpp
(`llama-bench`, installed), with matched settings. It should measure:
- teacher-forced logits first;
- decode at 4K and 32K, because that is the largest cost measured here;
- then 512-token prefill.

**The selector misses its 1.15 regret gate on both backends** (§5):
- Metal: 1 of 164 observations over the gate, max 1.17. A repeat measured max 1.14, with none over.
- MoltenVK: 5 of 164 over, max 1.34. A repeat measured 2 over, max 1.24.
- On the held-out cases, both backends miss at 16 × 512/528 × 4096 Bᵀ, by 1.56–1.70×.

Every miss is one choice: SMALL, or the matrix kernel, where SKINNY is faster, at 5–16 rows. The pattern reproduces;
its size varies by run. This is reported, not refit.

## Incident: two invalid runs

My first attempt started the routing jobs while the baseline launcher was still running: a background `pgrep` wait
failed to see the launcher. Between about 18:20 and 19:14 UTC the two processes shared the GPU.
- I stopped both and renamed both directories `*-INVALID-concurrent`, each with an `INVALID.txt` note.
- Every result in this report comes from the serial reruns that started at 19:14:57 UTC.
- After that point, one GPU process ran at a time, with a 30–60 s pause between jobs.
- No timing from the invalid runs is used, including two selector GATE_MISS results.

## Stage manifest

| Stage | Outcome | Notes |
|---|---|---|
| metal-precision, vulkan-precision | PASS | 18 format/scale pairs, 4,718,592 values bit for bit, on each backend |
| metal-stack, vulkan-stack | PASS | 12 counterbalanced rounds, 32 layers, prompts 17/63/65/127/512/2048 |
| metal-selector | **GATE_MISS** | 1 of 164 over 1.15 (max 1.166) |
| vulkan-selector | **GATE_MISS** | 5 of 164 over 1.15 (max 1.341) |
| metal-decode, vulkan-decode | PASS | contexts 4096 and 32768, 12 rounds |
| metal-soak | PASS | 20 minute buckets, 744 cycles |
| Routing discovery, 23 jobs | PASS | 7 formats × 6 role/epilogue cases × 8 M; m = 13–15; large M; MoltenVK Q6K bracket; bridge; no unsupported cells |
| Held-out selector, 2 jobs | PASS (2 misses each, reproducible) | 48 cases per backend |
| Second-seed validation, 14 jobs | PASS | M = 31/66/129/193, seed 2727, all formats and roles |
| Routed 32-layer stack, 2 jobs | PASS | prompts 17/31/128/193 plus 15 (AUTO only) |
| MoltenVK short-prompt routed stack | PASS | prompts 13/15/16; 0.96 / 0.85 / 0.79 of quantized SKINNY |
| Selector repeat, 2 jobs | Metal PASS (max 1.136); MoltenVK GATE_MISS (2 over, max 1.241) | the same shapes as the baseline; the first attempt failed to compile and is kept as FAILED |
| Real-model comparison | BLOCKED | no NNJava GGUF reader or GPU runner; no compatible checkpoint |
| Training-step trace | BLOCKED | no full training-step fixture |
| Conformance (portable, Metal, MoltenVK, lavapipe, cross-backend) | PASS | all exit 0; 0 failures (§7) |

## 1. Routing (Measured)

**Harness.** `-Dperf.only=route` (`PerfProbeConformance.route`) compares direct with the existing quantized AUTO on
identical packed bytes:
- **Direct** is `Quantize.unpackF16` into FP16 scratch, then `GemmF16` AUTO.
- Each case is a production role with its real FP16-C epilogue (table below).
- At m ≤ 16 the harness also times forced SKINNY and TILED. The verdict compares direct with the **fastest current
  path** in the same rounds.
- **Timing:** 12 counterbalanced rounds per case, each ramped to at least 20 ms of work.
- **Checks before timing:**
  - every arm is checked against an FP16-C epilogue reference;
  - C is pre-filled with NaN, and 64 guard words on each side are checked;
  - large cases always sample the corners and the first and last rows and columns.
- Format and block size are separate fixture fields, so Q4M/128 is a real case.

| Role | N × K | Epilogues |
|---|---|---|
| Q/O | 4096 × 4096 | NONE, RESIDUAL |
| K/V | 1024 × 4096 | NONE |
| up/gate | 14336 × 4096 | NONE, SILU with gate operand |
| down | 4096 × 14336 | RESIDUAL |

Every cell passed its checks, and no cell was unsupported. Epilogue variants of the same shape agree to within 0.03 of
the ratio throughout, so the tables below show the NONE row where a role has two epilogues; the full matrix is in
`routing-matrix.csv`.

### 1.1 Discovery: direct over the fastest current path, wall (seed 1515)

Each cell shows the median paired ratio, then the direct-vs-current outcome for that format, role and M:
- **D** means direct passes the rule;
- **K** means keep the current path (direct ≥ 1.05× and wins at most 2 of 12);
- **?** means inconclusive.

Wins out of 12 are in the CSV.

**Metal**

| Format | Role | 13 | 14 | 15 | 16 | 17 | 32 | 63 | 64 | 65 | 127 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q4K | K/V | 1.96 K | 1.81 K | 1.80 K | 1.69 K | 0.60 D | 0.60 D | 0.78 D | 0.78 D | 0.74 D | 0.76 D | 0.57 D |
| Q4K | Q/O | 1.30 K | 1.18 K | 1.13 K | 1.14 K | 0.91 D | 0.89 D | 0.85 D | 0.71 D | 0.60 D | 0.59 D | 0.52 D |
| Q4K | up/gate | 1.14 K | 1.04 ? | 0.98 ? | 0.97 ? | 0.76 D | 0.76 D | 0.71 D | 0.63 D | 0.55 D | 0.54 D | 0.48 D |
| Q4K | down | 1.40 K | 1.29 K | 1.27 K | 1.23 K | 0.91 D | 0.90 D | 0.84 D | 0.70 D | 0.60 D | 0.59 D | 0.51 D |
| Q4M/32 | Q/O | 1.36 K | 1.22 K | 1.17 K | 1.16 K | 0.89 D | 0.87 D | 0.82 D | 0.68 D | 0.58 D | 0.58 D | 0.50 D |
| Q4M/128 | Q/O | 1.51 K | 1.40 K | 1.34 K | 1.26 K | 0.87 D | 0.86 D | 0.82 D | 0.67 D | 0.60 D | 0.60 D | 0.52 D |
| Q5K | Q/O | 1.34 K | 1.22 K | 1.16 K | 1.14 K | 0.94 D | 0.93 D | 0.87 D | 0.73 D | 0.60 D | 0.59 D | 0.51 D |
| Q6K | K/V | 1.44 K | 1.32 ? | 1.30 ? | 1.20 ? | 0.63 D | 0.63 D | 0.82 D | 0.82 D | 0.77 D | 0.80 D | 0.59 D |
| Q6K | Q/O | 1.02 ? | 0.92 D | 0.93 D | 0.94 D | 1.01 ? | 1.00 ? | 0.94 D | 0.79 D | 0.65 D | 0.65 D | 0.56 D |
| Q6K | up/gate | 0.91 D | 0.84 D | 0.84 D | 0.84 D | 0.84 D | 0.83 D | 0.78 D | 0.69 D | 0.58 D | 0.58 D | 0.52 D |
| Q6K | down | 1.10 K | 1.01 ? | 0.97 ? | 0.98 ? | 0.99 ? | 0.97 ? | 0.94 D | 0.79 D | 0.65 D | 0.65 D | 0.56 D |
| Q4 | K/V | 2.58 K | 2.38 K | 2.37 K | 2.24 K | 0.67 D | 0.66 D | 0.85 D | 0.85 D | 0.80 D | 0.83 D | 0.62 D |
| Q4 | Q/O | 1.85 K | 1.68 K | 1.62 K | 1.56 K | 1.06 K | 1.04 ? | 0.98 ? | 0.81 D | 0.68 D | 0.67 D | 0.59 D |
| Q4 | up/gate | 1.76 K | 1.59 K | 1.52 K | 1.49 K | 0.89 D | 0.88 D | 0.84 D | 0.73 D | 0.61 D | 0.62 D | 0.56 D |
| Q4 | down | 2.02 K | 1.87 K | 1.82 K | 1.77 K | 1.05 ? | 1.03 ? | 0.98 ? | 0.82 D | 0.68 D | 0.68 D | 0.59 D |
| Q8 | Q/O | 1.64 K | 1.47 K | 1.42 K | 1.38 K | 0.99 ? | 0.97 ? | 0.92 D | 0.76 D | 0.65 D | 0.64 D | 0.56 D |
| Q8 | down | 1.75 K | 1.61 K | 1.57 K | 1.51 K | 0.97 ? | 0.95 ? | 0.94 D | 0.77 D | 0.65 D | 0.65 D | 0.56 D |

These Metal rows are omitted from the table:
- K/V and up/gate for Q4M/32, Q4M/128 and Q5K;
- K/V and up/gate for Q8;
- down for Q4M/32, Q4M/128 and Q5K.

They follow their format's pattern: **K** at 13–16, except Q4M/32 and Q5K up/gate, which are **?** at 15–16; then
**D** from 17 at 0.56–0.95.

**MoltenVK**

| Format | Role | 13 | 14 | 15 | 16 | 17 | 32 | 63 | 64 | 65 | 127 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q4K | K/V | 1.27 K | 1.15 K | 1.14 K | 1.08 K | 0.32 D | 0.33 D | 0.45 D | 0.45 D | 0.50 D | 0.74 D | 0.74 D |
| Q4K | Q/O | 0.99 ? | 0.87 D | 0.82 D | 0.80 D | 0.76 D | 0.77 D | 0.85 D | 0.85 D | 0.72 D | 0.75 D | 0.75 D |
| Q4K | up/gate | 0.93 D | 0.85 D | 0.80 D | 0.74 D | 0.87 D | 0.86 D | 0.87 D | 0.87 D | 0.74 D | 0.76 D | 0.76 D |
| Q4K | down | 1.06 K | 0.99 ? | 0.95 D | 0.87 D | 0.92 D | 0.91 D | 0.94 D | 0.94 D | 0.75 D | 0.78 D | 0.78 D |
| Q4M/32 | Q/O | 0.97 ? | 0.88 D | 0.82 D | 0.79 D | 0.74 D | 0.76 D | 0.83 D | 0.84 D | 0.72 D | 0.74 D | 0.74 D |
| Q4M/128 | Q/O | 1.08 K | 0.99 ? | 0.93 D | 0.94 D | 0.84 D | 0.85 D | 0.92 D | 0.92 D | 0.80 D | 0.83 D | 0.82 D |
| Q4M/128 | down | 1.11 K | 1.05 ? | 1.00 ? | 0.91 D | 0.99 ? | 0.99 ? | 1.00 ? | 1.00 ? | 0.84 D | 0.86 D | 0.86 D |
| Q5K | Q/O | 0.96 ? | 0.87 D | 0.82 D | 0.82 D | 0.78 D | 0.78 D | 0.84 D | 0.85 D | 0.72 D | 0.75 D | 0.74 D |
| Q6K | K/V | 1.33 K | 1.19 ? | 1.18 ? | 1.13 ? | 0.52 D | 0.52 D | 0.70 D | 0.70 D | 0.78 D | 1.14 K | 1.14 K |
| Q6K | Q/O | 0.89 D | 0.83 D | 0.84 D | 0.87 D | 1.19 K | 1.20 K | 1.31 K | 1.30 K | 1.09 K | 1.11 K | 1.11 K |
| Q6K | up/gate | 0.89 D | 0.89 D | 0.90 D | 0.90 D | 1.32 K | 1.30 K | 1.28 K | 1.28 K | 1.06 K | 1.08 K | 1.08 K |
| Q6K | down | 1.01 ? | 0.93 D | 0.88 D | 0.87 D | 1.42 K | 1.41 K | 1.45 K | 1.45 K | 1.15 K | 1.16 K | 1.16 K |
| Q4 | K/V | 2.23 K | 2.08 K | 2.07 K | 1.97 K | 0.58 D | 0.58 D | 0.78 D | 0.78 D | 0.87 D | 1.27 K | 1.27 K |
| Q4 | Q/O | 1.74 K | 1.60 K | 1.51 K | 1.44 K | 1.32 K | 1.33 K | 1.46 K | 1.46 K | 1.24 K | 1.27 K | 1.28 K |
| Q4 | up/gate | 1.81 K | 1.67 K | 1.57 K | 1.47 K | 1.55 K | 1.52 K | 1.51 K | 1.52 K | 1.28 K | 1.31 K | 1.31 K |
| Q4 | down | 1.99 K | 1.88 K | 1.79 K | 1.68 K | 1.59 K | 1.57 K | 1.68 K | 1.69 K | 1.32 K | 1.35 K | 1.34 K |
| Q8 | K/V | 2.05 K | 1.92 K | 1.93 K | 1.81 K | 0.56 D | 0.57 D | 0.77 D | 0.77 D | 0.86 D | 1.27 K | 1.27 K |
| Q8 | Q/O | 1.55 K | 1.42 K | 1.35 K | 1.30 K | 1.26 K | 1.27 K | 1.39 K | 1.39 K | 1.21 K | 1.25 K | 1.25 K |

These MoltenVK rows are omitted from the table:
- Q4M/32, Q4M/128 and Q5K: K/V, up/gate and down, except the Q4M/128 down row shown;
- Q8: up/gate and down.

- Q4M/32 and Q5K match Q4K to within 0.03.
- Q4M/128 runs 0.05–0.18 higher. Its K/V rows are **K** at 13–16 and **D** from 17 (0.38–0.86). Its up/gate rows
  are **D** from 15.
- Q8's up/gate and down rows are **K** throughout, at 1.23–1.77.

**What sets these crossovers (Measured kernel choices, in `routing-matrix.csv`):**
- **K/V at 17 rows.** On both backends, quantized TILED is a poor kernel for 1024 × 4096. Against SKINNY's 0.1–0.2 ms
  at 16 rows, TILED takes 0.37 ms on Metal and 0.78 ms on MoltenVK at 17 rows. That is why direct wins K/V by 0.32–0.67×
  at 17 rows and loses it at 16.
- **MoltenVK Q4 and Q8.** Their quantized TILED is fast: for 4096 × 4096 at m = 17–64 it takes 0.61 ms, against
  0.97–1.01 ms for Q4K. Direct pays the unpack plus a portable FP16 GEMM and never catches up.
- **Q6K below 17.** The SKINNY range ends at 13, so at 14–16 AUTO uses TILED, and direct beats TILED.
  - A forced SKINNY was legal there and much faster for K/V: on Metal 174 µs against AUTO's 360 µs, on MoltenVK 196–198
    against 478.
  - **The Q6K SKINNY limit costs about 2× on 14- to 16-row K/V products on both backends.** This is a measured selector
    finding for `QuantizedGemm`, separate from direct routing.

### 1.2 Large M and the MoltenVK Q6K bracket (Measured)

| Case | Metal | MoltenVK |
|---|---|---|
| Q4/32 and Q8/32 at m = 2048, all roles | 0.38–0.41 **D** | 1.05–1.20 **K** |
| MoltenVK Q6K at m = 256 | — | 0.97–1.08, **?** or **K** |
| MoltenVK Q6K at m = 512 | — | 0.91–0.95 **D**; down 1.02 **?** |
| MoltenVK Q6K at m = 1024 | — | 0.88–0.91 **D**; down 1.00 **?** |

### 1.3 Bridge to step 4: FP32 C, no epilogue (Measured)

On Metal, the bridge rows reproduce step 4's prefill gate:
- Q4K 4096 × 4096 at m = 17 is 0.95 here, against 0.94 in step 4;
- Q4 4096 × 4096 is 1.06 against 1.05;
- Q4 4096 × 4096 at m = 64 is 0.82 against 0.81.

The FP32-C rows match their FP16-C rows to within 0.04, so the FP16 output does not change any decision. On MoltenVK,
the bridge reproduces step 3's pattern: Q4K wins (0.75–0.93); Q4, Q6K and Q8 lose (1.09–1.69).

### 1.4 Frozen decisions and second-seed validation

I froze the decisions in `frozen-decisions.md` before validation. Validation used seed 2727 at M = 31, 66, 129 and
193, for all seven formats and every role and epilogue, on both backends.

- **Metal: every cell agrees with the frozen decision.**
  - Direct wins at all four M values for every K/V and up/gate cell, and for Q/O and down with Q4K, Q4M and Q5K
    (0.42–0.94).
  - Q/O and down with Q4, Q6K and Q8 are inconclusive or keep at 31 (0.96–1.06) and direct from 66 (0.53–0.69).
- **MoltenVK: every cell agrees, with one refinement.**
  - Q4K, Q4M/32 and Q5K win everywhere (0.33–0.91).
  - Q4M/128 down is inconclusive at 31 (1.00) and direct from 66.
  - Q4 and Q8 keep on everything except K/V.
  - Q6K keeps on Q/O, up/gate and down up to 129 rows. At 193 rows it is inconclusive (0.98–1.05), on the way to its
    512-row crossover.
  - **The refinement:** the frozen K/V range for Q4, Q6K and Q8 was 17–64 rows. Direct also wins at 65 (0.78–0.87,
    discovery) and at 66 (0.78–0.88, validation). It loses at 127–129 (1.14–1.29), and at 193 it is 1.00–1.11. The
    upper boundary lies between 66 and 127 and was not bracketed further.
- **No regressions.** No cell frozen as direct lost in validation.

### 1.5 The ordinary caller's workload: a routed 32-layer Q4K stack (Measured)

Arms: quantized AUTO (TILED above 16 rows), forced direct, the frozen route and resident FP16. 12 counterbalanced
rounds; wall medians.

| Backend | Tokens | Quantized TILED | Direct | Routed | Resident | Routed/TILED (wins) | Routed/direct |
|---|---:|---:|---:|---:|---:|---|---:|
| Metal | 17 | 232.4 ms (73 tok/s) | 188.8 ms (90) | 189.0 ms (90) | 133.8 ms (127) | 0.813 (12/12) | 0.999 |
| Metal | 31 | 235.8 (131) | 189.8 (163) | 189.7 (163) | 135.3 (229) | 0.804 (12/12) | 1.000 |
| Metal | 128 | 486.1 (263) | 247.0 (518) | 246.7 (519) | 194.2 (659) | 0.508 (12/12) | 0.999 |
| Metal | 193 | 876.6 (220) | 419.2 (460) | 419.8 (460) | 367.3 (525) | 0.479 (12/12) | 1.001 |
| MoltenVK | 17 | 397.1 (43) | 317.1 (54) | 315.4 (54) | 246.1 (69) | 0.791 (12/12) | 1.000 |
| MoltenVK | 31 | 401.0 (77) | 316.5 (98) | 316.3 (98) | 247.0 (126) | 0.792 (12/12) | 0.999 |
| MoltenVK | 128 | 767.4 (167) | 581.7 (220) | 585.2 (219) | 510.9 (251) | 0.761 (12/12) | 1.003 |
| MoltenVK | 193 | 1404.9 (137) | 947.9 (204) | 946.6 (204) | 876.8 (220) | 0.673 (12/12) | 0.998 |

- **Routes used** (`block-selected` lines, all seven projections):
  - **Metal, 17 and 31 tokens:** SIMDGROUP_MATRIX for q, o, up, gate and down, after unpack; SMALL for k and v.
    From 128 tokens, every projection uses SIMDGROUP_MATRIX.
  - **MoltenVK, 17 and 31 tokens:** SMALL for q, k, v and o; TILED for up, gate and down. At 128 tokens, TILED except
    SMALL for k and v; at 193, TILED everywhere.
  - For Q4K, the frozen thresholds are at or below 17 tokens on both backends, so routed equals direct at these
    prompts. They differ only at 13–16 (§1.6).
- **Errors:** every arm's layer-0 stages are within their bounds; the worst is 0.188 of the bound. Direct and resident
  are **bit for bit** identical at every prompt on both backends: the scratch-unpacked W_down against the resident
  copy, and the layer-0 output.
- **At 15 tokens** the harness ran AUTO alone (SKINNY): 169.2 ms on Metal and 262.1 ms on MoltenVK. §1.6 covers
  routing at 13–16 tokens.

### 1.6 MoltenVK short prompts, 13–16 tokens

This section uses the 32-layer Q4K stack with arms 0 and 4 only. Arm 0 is quantized AUTO, which is SKINNY at these
row counts; the harness labels it "TILED". Arm 4 is the frozen MoltenVK route. 12 counterbalanced rounds, wall medians.
The compare mode had to be enabled at ≤ 16 tokens for this run (§9).

| Tokens | Quantized AUTO (SKINNY) | Routed | Routed/AUTO (wins) | Routes taken |
|---:|---:|---:|---|---|
| 13 | 209.9 ms (62 tok/s) | 201.9 ms (64) | 0.963 (11/12): inconclusive | up, gate direct; the rest SKINNY |
| 15 | 246.7 (61) | 209.3 (72) | **0.847 (12/12)** | q, o, up, gate, down direct; k, v SKINNY |
| 16 | 264.3 (61) | 209.8 (76) | **0.791 (12/12)** | the same |

- **On MoltenVK, routing helps the whole stack from 15 tokens:** 0.85× at 15 and 0.79× at 16.
- At 13 tokens only up and gate are routed, and the stack gains 4%, below the 5% margin. On the stack alone, 13
  tokens is inconclusive.
- The routed arm's checks: layer-0 stages are within 0.161–0.186 of their bound. The decode token after it is
  unchanged: SKINNY everywhere, 20.6 ms for both arms.

**On Metal**, the frozen route keeps SKINNY up to 16 tokens, so the routed arm there would equal AUTO. It was not run.
At 13–16 rows, SKINNY is 1.13–1.96× faster than direct for every Q4K projection except up/gate. For up/gate the two
are within 4% at 14–16 rows (§1.1).

### 1.7 What is needed before a production route (not done here)

- **Measured:**
  - the routing table above;
  - the FP16-C epilogue checks;
  - the direct/resident bit-for-bit identity;
  - the scratch size (§6).
- **Not verified:**
  - explicit caller permission;
  - the finite-range eligibility of weights for FP16;
  - behaviour in reproducible mode;
  - the fallback when scratch runs short.

  These need the public composite entry point, which does not exist at this revision. **This is a measured routing
  proposal, not a production route.**

## 2. The whole 32-layer Q4K stack, baseline prompts (Measured)

12 counterbalanced rounds of four arms: quantized TILED, two-pass (unpack, cast, FP16 GEMM), direct and resident.
Wall medians; tok/s in brackets.

| Backend | Tokens | TILED | Two-pass | Direct | Resident | Direct/TILED | Direct/resident (paired Δ) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Metal | 17 | 233.0 (73) | 412.6 (41) | 189.3 (90) | 133.8 (127) | 0.813 | 1.415 (+55.5 ms) |
| Metal | 63 | 255.7 (246) | 423.3 (149) | 200.3 (315) | 145.0 (434) | 0.783 | 1.379 (+55.0) |
| Metal | 65 | 478.9 (136) | 499.6 (130) | 275.6 (236) | 223.7 (291) | 0.576 | 1.237 (+53.4) |
| Metal | 127 | 493.9 (257) | 528.3 (240) | 298.8 (425) | 244.3 (520) | 0.605 | 1.222 (+54.4) |
| Metal | 512 | 1,779.7 (288) | 943.4 (543) | 721.0 (710) | 667.7 (767) | 0.402 | 1.073 (+48.1) |
| Metal | 2048 | 8,610.5 (238) | 3,599.6 (569) | 3,314.7 (618) | 3,243.1 (631) | 0.384 | 1.020 (+67.1) |
| MoltenVK | 17 | 392.1 (43) | 531.1 (32) | 314.1 (54) | 243.8 (70) | 0.801 | 1.285 (+69.5) |
| MoltenVK | 63 | 408.4 (154) | 559.5 (113) | 342.0 (184) | 273.3 (231) | 0.837 | 1.252 (+68.7) |
| MoltenVK | 65 | 728.6 (89) | 747.4 (87) | 530.9 (122) | 460.7 (141) | 0.729 | 1.153 (+70.5) |
| MoltenVK | 127 | 737.4 (172) | 785.6 (162) | 568.5 (223) | 498.7 (255) | 0.771 | 1.139 (+69.4) |
| MoltenVK | 512 | 3,043.8 (168) | 2,296.1 (223) | 1,940.5 (264) | 1,920.3 (267) | 0.653 | 1.046 (+80.6) |
| MoltenVK | 2048 | 12,154.7 (168) | 8,437.5 (243) | 8,104.0 (253) | 8,046.2 (255) | 0.670 | 1.014 (+111.3) |

- **Direct over TILED and two-pass:** direct beats quantized TILED and two-pass in 12 of 12 paired rounds at every
  prompt on both backends. The one exception is MoltenVK two-pass at 2048 tokens, which direct beats in 11 of 12.
- **Direct over resident:** direct is slower than resident in every paired round, except one round at MoltenVK 512,
  one at Metal 2048 and two at MoltenVK 2048.
- **Unpack cost:** the unpack is a fixed 48–67 ms per pass on Metal (about 1.7 ms per layer) and 69–111 ms on MoltenVK.
  That is why the resident fraction rises with prompt length.
- **Against earlier steps:** step 4 measured 654 tok/s direct and 711 resident at 512 tokens on Metal, a ratio of 1.087.
  This run measured 710 and 767, a ratio of 1.073. The ratios agree. The absolute numbers are session measurements and
  are compared only within a run.
- **Caveat:** the synthetic stack reuses one layer's weights for all 32 layers. A real model streams 32 distinct
  layers.

## 3. Decode at 4K and 32K: the host and GPU spans (Measured; batch one, Q4K, 12 rounds, medians in ms)

| Backend | Context | Encoder create | Record | Submit call | Wait | Wall | GPU | Wall − GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Metal | 4096 | 0.005 | 1.222 | 1.795 | 16.703 | 19.628 | 16.098 | 3.599 |
| Metal | 32768 | 0.006 | 1.017 | 1.680 | 26.546 | 29.227 | 26.052 | 3.184 |
| MoltenVK | 4096 | 0.006 | 1.201 | 2.241 | 21.916 | 25.504 | 21.448 | 4.122 |
| MoltenVK | 32768 | 0.006 | 0.992 | 2.265 | 32.196 | 35.429 | 31.679 | 3.886 |

- **Setup:** one submission per token, uploading 8,192 bytes.
- **Delta from 4K to 32K:**
  - Metal: +9.60 ms wall, +9.95 GPU and +9.84 wait;
  - MoltenVK: +9.93 wall, +10.23 GPU and +10.28 wait.
  - Record (−0.2 ms) and submit (−0.1 to +0.02 ms) do not grow.

**Metal per-stage GPU time** (dispatch timestamps, 32 layers; these sum to within 0.5 ms of the GPU time):

| Stage | 4096 | 32768 | Δ |
|---|---:|---:|---:|
| `attention.decode` | 2.180 | 11.897 | **+9.717** |
| `attention.combine` | 0.316 | 0.535 | +0.219 |
| `qgemm.skinny` (224 dispatches) | 11.885 | 11.763 | −0.122 |
| `norm.rms` | 0.959 | 0.987 | +0.028 |
| `rope` | 0.225 | 0.236 | +0.011 |
| `kv.write` | 0.130 | 0.142 | +0.012 |

- **The attention kernel at 32K (Derived):**
  - **Data volume:** the FP16 KV cache read per token is 32 layers × context × 8 KV heads × 128 × 2 (K and V) × 2 bytes.
    That is 0.54 GB at 4K and 4.29 GB at 32K.
  - **Effective bandwidth:** `attention.decode` reads them at about 250 and 360 GB/s.
  - **Bandwidth floor:** the extra 3.76 GB would take 6.9 ms at the M4 Max's nominal 546 GB/s, which is not measured
    here. So of the measured 9.7 ms, about 2.8 ms is above the bandwidth floor.
  - **Next steps** are a quantized KV cache (bytes) or a better split-K decode kernel (the 2.8 ms).
- **MoltenVK stage attribution is unavailable.** Its dispatch timestamps add up to 11.9 ms of a 21.4 ms GPU time at 4K,
  and to 13.5 of 31.7 at 32K. They show `attention.decode` at 2.13 → 3.93 ms, which would mean about 1.1 TB/s; that is
  impossible. Only the whole-submission GPU time is trustworthy there.
- **The host gap.** Wall time exceeds GPU time by 3.2–3.6 ms per token on Metal: about 1.0–1.2 ms of recording,
  1.7–1.8 ms in the submit call and 0.5–0.6 ms of completion latency (wait minus GPU time). That is the second-largest measured per-token
  cost.

## 4. Sustained throughput: 20 minutes on Metal (Measured)

- **Workload:** a separate process with `block.quantPrefill=dequant`. The prefill route is the direct route on all
  seven projections (`block-selected|Q4K|prefill|512|q=UNPACK16+SIMDGROUP_MATRIX ...`); decode uses SKINNY.
- **Each cycle:** one 512-token prefill, then 32 decode tokens at a fixed position of 4096.
- **Aggregates:** total tokens over total wall time. Latencies are from the 24,552 raw observations.

| Window | Cycles | Prefill tok/s | Prefill wall p50 / p90 ms | Decode tok/s | Decode wall p50 / p90 ms | Decode GPU p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| Minutes 1–2 | 82 | 618.2 | 756.1 / 1,034.2 | 49.01 | 18.655 / 24.852 | 16.314 |
| Minutes 3–20 | 662 | 562.5 | 883.6 / 988.6 | 44.51 | 22.231 / 24.573 | 20.200 |
| All 20 minutes | 744 | **568.2** | 881.0 / 993.7 | **44.96** | 22.155 / 24.603 | 20.124 |

| Minutes | Prefill tok/s | Decode tok/s |
|---|---|---|
| 1, 2, 3, 4 | 702, 537, 441, 524 | 54.5, 43.4, 38.1, 42.1 |
| 5–12 | 579–590 | 45.4–46.3 |
| 13–17 | 574–582 | 44.8–45.4 |
| 18, 19, 20 | 551, 522, 519 | 44.0, 42.4, 42.2 |

- **Thermal state:** "nominal" at the start; "fair" from minute 1 to the end, at every one of 21 samples.
- **The slowdown is on the GPU:** GPU time follows wall time (decode GPU p50 rose from 16.3 to 20.2 ms), so it is not
  host overhead. That fits a thermally reduced clock.
- **Memory:** sampled at warm-up and every minute, with high-water marks after every cycle. It did not change:
  - 886.2 MiB used and 974.5 MiB reserved;
  - 16 blocks, 113 allocations and 19 driver block allocations;
  - device usage 976.2 MiB.
- **No MoltenVK soak:** the plan defines only a Metal soak.

## 5. The dense selector (Measured)

### 5.1 The 164 archived observations (`metal-selector`, `vulkan-selector`; 10 alternating rounds)

GPU regret is AUTO's median over the fastest forced kernel's median in the same observation.

| Backend | Observations | Worst GPU regret | Over 1.15 | Over 1.10 | Unchecked batched rows |
|---|---:|---:|---:|---:|---:|
| Metal | 164 | 1.166 | 1 | 2 | 70 |
| MoltenVK | 164 | 1.341 | 5 | 5 | 54 |

**Every case over 1.10:**

| Backend | Section | m × n × k, layout | AUTO picked | Fastest | AUTO µs | Fastest µs | GPU regret | Wall regret | AUTO / same kernel forced |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Metal | decode-grid | 16 × 4096 × 4096, Bᵀ | SMALL | SKINNY | 396.2 | 339.8 | 1.166 | 1.167 | 1.006 |
| Metal | decode-grid | 16 × 11008 × 4096, Bᵀ | SIMDGROUP_MATRIX | SKINNY | 973.4 | 884.1 | 1.101 | 1.100 | 1.008 |
| MoltenVK | rows-check | 5 × 11008 × 4096, B | SMALL | SKINNY | 1,363.9 | 1,017.2 | 1.341 | 1.335 | 1.005 |
| MoltenVK | decode-grid | 16 × 11008 × 4096, Bᵀ | SMALL | SKINNY | 1,417.7 | 1,135.7 | 1.248 | 1.246 | 1.000 |
| MoltenVK | decode-grid | 16 × 4096 × 4096, Bᵀ | SMALL | SKINNY | 549.9 | 464.4 | 1.184 | 1.181 | 1.003 |
| MoltenVK | rows-check | 5 × 4096 × 4096, B | SMALL | SKINNY | 458.5 | 394.4 | 1.163 | 1.161 | 1.004 |
| MoltenVK | rows-check | 6 × 11008 × 4096, B | SMALL | SKINNY | 1,460.8 | 1,263.3 | 1.156 | 1.153 | 0.996 |

- **These are real misses, not drift:**
  - AUTO's time matches the same kernel forced to within 1%;
  - GPU and wall regret agree.
- **All misses share one kind of choice:** SMALL or the matrix kernel is chosen where SKINNY is faster, at 5–16 rows
  and n ≥ 4096.
- **Not every observation of a shape misses:** the same 16 × 4096 × 4096 Bᵀ shape is a miss in the decode-grid section
  (1.17 and 1.18) but only 1.04–1.05 in the sweep section, where SMALL ran at 315–332 µs instead of 396–550.
- **Step 4 comparison:** step 4 reported 1.105 on Metal over all observations.

**A repeat in a fresh process** (`selector-repeat2-*`, run after the routing work; Measured):

| Backend | Worst GPU regret | Over 1.15 | Over 1.10 | Worst case |
|---|---:|---:|---:|---|
| Metal | 1.136 | 0 | 2 | decode-grid 16 × 4096 × 4096 Bᵀ, SMALL against SKINNY |
| MoltenVK | 1.241 | 2 | 4 | decode-grid 16 × 11008 × 4096 Bᵀ, SMALL against SKINNY |

- **The same shapes top both runs, in the same direction.** These are the 16-row Bᵀ projections and the 5-row ordinary
  projections, at n = 3456, 4096 and 11008.
- **The magnitude varies between runs:**
  - Metal's worst is 1.17 in the baseline and 1.14 in the repeat.
  - MoltenVK's worst 5 × 11008 × 4096 case is 1.34 in the baseline and 1.18 in the repeat.
- **The baseline GATE_MISS stands as measured.** The plan's rule is that a slower first observation is reported even
  when a repeat is faster.
- **The pattern is the result:** at 5–16 rows the cost model underprices SMALL relative to SKINNY for n ≥ 3456.
- **Next:** this needs a refit on new data, not on these validation cases.
- An earlier repeat attempt (`selector-repeat*-FAILED-compile`) failed on a test-compile error in my harness edit
  (§9). It measured nothing.

### 5.2 Held-out 31/32/33-group cases (Measured; not used for fitting)

The cases:
- N = 496, 512 and 528 with Bᵀ;
- N = 1984, 2048 and 2112 with B;
- M = 1, 3, 8 and 16;
- K = 4096 and 14336;
- batch one; 10 alternating rounds.

That is 48 cases per backend.

| Backend | Worst GPU regret | Over 1.15 | Same-kernel spread |
|---|---:|---:|---:|
| Metal | 1.695 | 2 | ≤ 1.9% |
| MoltenVK | 1.589 | 2 | ≤ 3.2% |

- **The 16-row, K = 4096 Bᵀ boundary is a reproducible miss on both backends.**
  - At N = 512 and 528 (32 and 33 column groups), AUTO picks SMALL: 114 µs on Metal and 122 µs on MoltenVK.
    SKINNY takes 68 µs and 77–78 µs.
  - At N = 496 (31 groups) AUTO picks SKINNY correctly.
  - The step 3 repair restored 1.14.1's transposed-B estimate from 32 groups. At 16 rows, that estimate overprices
    SKINNY.
  - With K = 14336, the same N and M are picked correctly.
- **Next largest:** 3 × 2112 × 4096 with B, at 1.03 on Metal and 1.10 on MoltenVK (SMALL against SKINNY).
- **Everything else** is within 1.07.

## 6. Memory (Measured and Derived)

- **The direct path's scratch** is one FP16 buffer of n·k halves, sized for the largest projection:
  14336 × 4096 × 2 bytes = **112 MiB**. It is allocated once and reused by every projection (`Products.w16`).
- **The two-pass path** also needs a 224 MiB FP32 buffer. That is a second reason to prefer direct.
- **The soak's working set** (direct prefill plus decode) was 886.2 MiB used and 974.5 MiB reserved, including the
  112 MiB scratch. It was constant for 20 minutes.
- **Packed Q4K weights** for one layer of this shape are about 117 MiB (Derived, 4.5 bits per weight). The fixture
  reuses one layer.
- **Resident FP16 weights** for the same layer are 416 MiB. A real 32-layer 8B model would need about 13 GiB resident,
  against about 3.7 GiB packed plus 112 MiB of scratch.

## 7. Correctness

- **Precision gate:**
  - `unpackF16` is bit for bit on both backends: 18 format/scale pairs and 4,718,592 values, including 213,600 ties,
    1,277,550 subnormals and 27,785 overflows.
  - The gate ran first on each backend, before any timed stage.
- **Routing:** every arm of every case was checked against its own reference before timing. That covers the FP16-C
  epilogue references, NaN-filled C and the guard words. No case failed.
- **Stacks:** layer-0 stage checks are ≤ 0.19 of the bound for every arm. Direct and resident are bit for bit identical,
  in both weights and output, at all nine prompt lengths compared on both backends (17, 31, 63, 65, 127, 128, 193,
  512 and 2048).
- **Conformance after the timed work** (21:58–22:06 UTC, on this source; `conformance.txt`). Every Maven exit status
  was 0:

  | Suite | Tests | Failures | Errors | Skipped |
  |---|---:|---:|---:|---:|
  | Portable `mvn -o clean verify` | 575 | 0 | 0 | 283 |
  | Metal hardware, all modules | 575 | 0 | 0 | 166 |
  | Metal: `MetalComputeTest` / primitives | 49 / 87 | 0 | 0 | 4 / 15 |
  | MoltenVK hardware, all modules | 575 | 0 | 0 | 163 |
  | MoltenVK: `VulkanComputeTest` / primitives | 52 / 87 | 0 | 0 | 4 / 15 |
  | lavapipe (Docker; llvmpipe, LLVM 20.1.2): compute and primitives | 139 | 0 | 0 | 19 |
  | Cross-backend (Metal against MoltenVK) | pass | 0 | 0 | — |

  The skips are tests for the other backends, and the benchmark-only and opt-in tests that need their `-D` switches.

## 8. Blocked items

- **Real-model comparison (BLOCKED).** What is available and what is missing:
  - llama.cpp is installed (`/opt/homebrew/bin/llama-cli` and `llama-bench`).
  - NNJava (`~/Dynamis/AI-extra/NeuralNetworks`) has no GGUF reader and no DynamisGPU dependency in its sources. Its
    GPU model runner is a roadmap item.
  - The only local GGUF belongs to another application and is a 26B mixture-of-experts model, so it does not match this
    architecture. It was not used.
  - Following the plan, no large model was fetched and no adapter project was started.
  - **The first comparison to run, once an adapter exists:** a Llama-3-8B-class Q4_K_M checkpoint against
    `llama-bench`, on the same token IDs. Same contexts, KV dtype and batch one. Check teacher-forced logit differences,
    top-1 agreement and non-finite counts first. Then measure:
    - decode p50/p95 at 4K and 32K, the largest cost measured here;
    - 512-token prefill, warmed and sustained;
    - time to first token and peak memory.
- **Training-step trace (BLOCKED).** There is no full training-step fixture. The only optimizer test is
  `InferenceConformance.optimizerMatchesItsReferenceBitForBit`, a unit test. The first useful trace would be one
  transformer block's forward, backward and AdamW step in one submission, with the same host/GPU span breakdown as §3.

## 9. Harness changes (test only; uncommitted while measuring, committed locally afterwards)

- **`GpuBenchmark`:**
  - counterbalanced orders: A B D C / B C A D / C D B A / D A C B, and AB/BA for two arms;
  - an optional 20 ms ramp;
  - `traced()` spans for create, record, submit, wait, wall and GPU.
- **`BenchRaw` (new):** `raw-*` records with a run id, so every paired observation is archived.
- **`PerfProbeConformance`:**
  - `route`, `bridge` and `heldout` entries;
  - FP16-C epilogue references;
  - NaN-filled C and guard checks;
  - format and block size as separate fields;
  - raw-product records.
- **`TransformerBlockConformance`:**
  - a `role` per weight;
  - the routed arm (`-Dblock.route`) and selectable arms (`-Dblock.compareModes`);
  - all seven routes printed;
  - direct/resident parity;
  - raw-pass spans;
  - raw-soak and raw-memory records with high-water marks;
  - `block-sustained-total`;
  - since the routed stack, the compare mode runs at ≤ 16 tokens when a route is given.

## 10. Evidence and reproduction

Run directories, kept outside the checkout, under `~/Dynamis/Layer2-Geometry-Animation/DynamisGPU-step5-runs/`:

| Directory | Contents |
|---|---|
| `baseline-20261126-1414-serial/` | The nine launcher stages: `manifest.jsonl`, `environment.json`, per-stage `command.txt`, `suite.xml`, `maven.log`, `thermal.csv` |
| `routing-20261126-1414-serial/` | Discovery, m = 13–15, large M, Q6K bracket, bridge, held-out; `progress` |
| `phase2b-20261126-serial/` | `frozen-decisions.md`, validation, routed stacks, short-prompt stack, selector repeat; `progress` |
| `*-INVALID-concurrent/` | The two invalid attempts, kept with `INVALID.txt` |

`docs/evidence/benchmarks-1.15-step5/` holds:

| File | What it holds |
|---|---|
| `manifest.jsonl` | Every stage and job: run, start and end UTC, outcome and note, including the invalid and failed attempts |
| `environment.json` | Commit, working-tree delta, OS, hardware, Maven/JDK and power state |
| `commands.md` | Reproducible commands |
| `stack-raw-pass.csv`, `routed-stack-raw-pass.csv` | Every paired whole-stack pass (arm, round, order, wall, GPU) |
| `decode-raw-pass.csv`, `decode-stages.txt` | Decode spans per round; span medians and the per-stage GPU table |
| `routing-raw-product.csv.gz`, `validation-raw-product.csv.gz` | Every routing and validation observation |
| `routing-matrix.csv`, `validation-matrix.csv` | Per case: ratio, p10/p90, wins, best current path, kernels used and verdict |
| `frozen-decisions.md` | The decisions as frozen before validation |
| `selector-{metal,vulkan}.csv`, `*-result.json`, `*-worst.md` | The 164 archived selector observations, with summary and worst cases |
| `selector-*-repeat.csv`, `*-repeat-worst.md` | The selector repeat |
| `heldout-raw-product.csv.gz`, `heldout-summary.csv` | The held-out selector cases |
| `soak-raw.csv.gz`, `soak-summary.md`, `soak-memory.csv`, `soak-thermal.csv` | The 20-minute soak: every observation, windows, per-minute table, memory and thermal state |
| `conformance.txt` | The conformance runs and their exit statuses |
