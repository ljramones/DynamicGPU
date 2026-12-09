# DynamisGPU 1.15 step 6: dense selector repair, quantized SKINNY composites, an hour on AC, and decode attribution

Raw evidence links open the matching member at the archive tag. To rerun commands that use `docs/evidence/`, extract the [evidence ZIP](https://github.com/ljramones/DynamisGPU/releases/download/evidence-1.15/dynamisgpu-evidence-1.15.zip) at the repository root.

- **Date:** 2026-11-26/27 (UTC). GPU stages ran 23:26 to 04:50 UTC (5 h 24 min, 23:26:15–04:50:25, one GPU job at a time); the offline §1 rescoring and the
  grid freeze came first (grids frozen 23:23:57 UTC).
- **Branch:** `perf/1.15`, local only, not pushed. Baseline `f8fb938` (step 5 report; production as at step 5).
  Commits from this step, in order:

  | Commit | What | Production change |
  |---|---|---|
  | `c0f3b7b` | harness: reference sentinel, file-driven dense grid, batched output checks, legacy selector pick | none |
  | `66b508b` | harness: quantized SKINNY composites (`qskinny`), m = 1 decode attribution (`decode1`), block mode 5 | none |
  | `86f6118` | **fix(gemm):** dense FP16 cost model refit for single B^T products below full occupancy (C1) | `GemmF16.Costs` |
  | `b4504bf` | **fix(quantized):** Q6K keeps SKINNY through 16 rows when W has ≤ 1024 rows | `QuantizedGemm` |
  | (this commit) | this report, the evidence, the plan, the review and the lock helper | none |

- **Machine:** Apple M4 Max, macOS 27.0.1 (26A434), Temurin 25.0.4, Maven 3.10.2, AC power with the lid open, the
  existing power setting (AC Automatic, `powermode 0`), every GPU job under `caffeinate -i` and the per-user benchmark
  lock. The battery was at 80% and charging when segment 1 (the soak) started and "AC attached; not charging" from
  segment 2. Backends: Metal and MoltenVK (Vulkan SDK 1.4.341.0).
- **Plan:** [benchmarks-1.15-step6-test-plan.md](benchmarks-1.15-step6-test-plan.md).
  **Data:** [evidence/benchmarks-1.15-step6/](https://github.com/ljramones/DynamisGPU/tree/evidence-1.15/docs/evidence/benchmarks-1.15-step6) (README there). Full attempts, Maven
  logs and Surefire XML: `DynamisGPU-step6-runs/run-20261126/` beside the checkout, indexed by stage and attempt in
  `raw/index.csv`.

Labels: **Measured** = in the evidence; **Derived** = computed from it; **Proposal** = not implemented. Every number
from the transformer stack describes the synthetic stack (one physical layer's Q4K weights for 32 logical layers),
not a real model.

## For Larry

| Item | Verdict | Decisive measurement | Next dependency |
|---|---|---|---|
| Dense FP16 AUTO refit C1 (`86f6118`) | **ship locally** (gate met in 3 of 4 conditions; the one miss is on a seam C1 does not change) | Validation inventory (294 shapes, frozen before fitting): 0 over 1.15 on both backends warm (max 1.136 Metal, 1.133 MoltenVK); loaded (after a 10-minute soak preload): Metal 0 over (max 1.140), MoltenVK **1 over** (5×4352×4096 ordinary B, SMALL picked, SKINNY faster: 1.168 GPU, 1.165 wall; the step 5 estimator picks the same kernel, 1.174), so the gate is a GATE_MISS in that one condition; the step 5 estimator on the same runs: 26 and 27 over, max 2.29 | review; conformance PASS on all five suites; the ordinary-B 3–5-row seam (SMALL vs SKINNY) needs its own frozen holdout before any refit |
| Q6K K/V SKINNY through 16 rows (`b4504bf`) | **ship locally** | SKINNY/AUTO wall 0.32–0.40 at m = 14–16 on both backends (seed 1616); 4096-row Q/O keeps 13 (SKINNY 1.03–1.17× slower at 15–16) | review |
| Direct FP16 unpack route from 17 rows (stack mode 4) | **keep opt-in** | Stack at 17 tokens: 0.813× (Metal) and 0.797× (MoltenVK) the public route's wall time, 12/12; no change at 15–16 | the opt-in API in §6; model-quality evidence |
| Composite quantized SKINNY beyond 16 rows | **investigate** (keep experimental) | Products: K/V 0.27–0.79× TILED at 17–47 rows on both backends, both seeds. Stack: 0.964× the direct route at 17 on Metal (inside the 5% margin); 1.02–1.03× slower at 31–33 on MoltenVK | a production encode path, and a role/format table that survives the stack |
| Sustained Metal throughput | **measured** | Hour: 625.5 prefill / 48.73 decode tok/s; final ten minutes 637.3 / 49.52; not stable by the predeclared rule (a ~28-minute, ~5% oscillation) | a power-mode or charging-state matched run, if wanted |
| Decode | **investigate** | 224 projections ≈ 12.9 ms of a 20.5 ms token at 4K (Metal); Q4K GEMV at 0.90× the speed of FP16 SKINNY over the same bytes; host gap 2.13 ms | a fused-dispatch or graph-replay experiment; see §5 |
| llama.cpp baseline | **measured** | Llama 3.1 8B Q4_K_M, build b1b770d90: pp512 890 tok/s, tg128 87.5 / 61.3 / 33.1 tok/s at depth 0 / 4096 / 32768 (warm); after load (04:33 UTC) pp512 879, tg128 87.9 / 78.2 / 27.9; the two runs differ by up to 28% at depth, beyond their own spread, so these are a range, not a figure | NNJava (not authorized here) |
| Conformance of the candidate (`b4504bf`) | **measured: PASS** | Portable, native Metal, MoltenVK, lavapipe (llvmpipe in Docker) and cross-backend: 0 failures, counts equal to step 5 (§7) | none |
| Direct FP16 at exactly 16 rows on MoltenVK (Q4K Q/O, up/gate, down) | **investigate** | Wider screen, seed 1616: direct / SKINNY 0.72–0.87 (12/12), against Metal 1.02–1.21; Q4K K/V at 16 on MoltenVK 1.05–1.09 (seed 1616) | a second seed, m = 12–16, a stack mode with direct from 16 on MoltenVK |
| Blocked | **none** | Every stage ran; Docker was available for lavapipe | — |

Worst held-out regret per backend (validation inventory, candidate): **Metal 1.140, MoltenVK 1.168** (both loaded, both 5×4352×4096 ordinary B; warm 1.136 and 1.133).

Short-prompt decisions that changed when composite SKINNY was a comparator (seed 1616, 33 cases): direct stops being a
challenger for **Q4K K/V at 17–31 and 33 (Metal), 17 (MoltenVK)** and **Q6K K/V at 17–24 (Metal), 17 (MoltenVK)**, which
become keep; Q6K K/V at 33 (Metal) and 24 (MoltenVK) and Q4K K/V at 33 (MoltenVK) become inconclusive; Metal **Q4/32 and
Q8/32 Q/O at 17–24** move from inconclusive to keep. Nothing moved toward direct. The table is
`qskinny/decision-changes-s1616.csv`. In the wider screen (§4, 64 cases at 17–33 rows), 28 direct challengers stop
being challengers: K/V in Q4M/32, Q4M/128 and Q5K/256 on both backends (keep at 17 and mostly at 24 and 33), Q4K Q/O at 17
(keep on Metal, inconclusive on MoltenVK), Q4K down at 17 (both) and 24 (MoltenVK), and Q4K up/gate at 17 on MoltenVK
(`qskinny/decision-changes-ext-s1616.csv`).

## 1. Corrected step 5 routing (Measured, rescoring only)

The scorer (`analysis/route6.py`, with a raw-CSV reader and `--selftest`, which includes the plan's case where direct
beats AUTO but loses to forced SKINNY) names **one comparator per case**: the arm with the lowest median wall time among
AUTO, forced TILED and forced SKINNY, ties broken AUTO, TILED, SKINNY. The same arm is used for the paired ratio and the
win count. Rule for 12 rounds: direct at ratio ≤ 0.95 and ≥ 10 wins; keep at ≥ 1.05 and ≤ 2 wins; otherwise
inconclusive.

- 1,038 discovery/bridge/large cases and 336 validation cases reproduced, every round complete; **0 exact ties**.
- Discovery: 601 direct, 365 keep, 72 inconclusive. **Seven moved from inconclusive to keep**, exactly the plan's list:
  Q6K/256 K/V at 14, 15 and 16 rows on both backends, and MoltenVK Q4M/128 down with residual at 14
  (`routing-delta.csv`). Every direct decision held. Validation: **0 changes** (`validation-delta.csv`).
- Epilogue rows stay separate: Metal Q6K Q/O at 63 is 0.944 without an epilogue (direct) and 0.958 with residual
  (inconclusive).

The six Q6K K/V moves are the cases where direct beat AUTO (TILED, 0.39–0.49×) but SKINNY beat direct (1.13–1.32×); they
motivated the Q6K fix in §4.

## 2. An hour on AC (Measured; Metal, synthetic 32-layer Q4K stack, direct prefill)

Same duty cycle as step 5: each cycle is one 512-token prefill plus 32 single-token decodes at a fixed position of 4095.
Production `f8fb938`, harness `c0f3b7b`. 300 s idle before (thermal nominal), unpack conformance on both backends before
(18 format/scale pairs, 4,718,592 values bit for bit), the reference kernel before and after. Throughput = phase tokens
/ the sum of that phase's measured wall seconds (wall includes the GPU work).

| Window (minutes) | Prefill tok/s | Decode tok/s | Prefill wall p50 / p90 ms | Decode wall p50 / p90 ms | Decode GPU p50 ms | Decode wall − GPU p10 / p50 / p90 ms |
|---|---|---|---|---|---|---|
| **1–60 (full hour)** | **625.5** | **48.73** | 820.5 / 859.8 | 20.50 / 22.01 | 18.42 | 1.75 / 2.13 / 2.31 |
| 1–20 | 627.8 | 48.78 | 827.3 / 858.5 | 20.53 / 22.10 | 18.42 | 1.78 / 2.14 / 2.33 |
| 3–20 | 617.5 | 48.23 | 834.3 / 859.6 | 20.68 / 22.17 | 18.58 | 1.79 / 2.14 / 2.33 |
| 1–10 | 651.8 | 50.24 | 799.2 / 828.5 | 19.80 / 21.46 | 17.76 | 1.75 / 2.12 / 2.29 |
| 11–20 | 603.9 | 47.31 | 847.4 / 864.3 | 21.01 / 22.40 | 18.86 | 1.88 / 2.19 / 2.35 |
| 21–30 | 633.8 | 49.62 | 805.7 / 845.6 | 20.06 / 21.47 | 18.03 | 1.72 / 2.11 / 2.27 |
| 31–40 | 628.5 | 48.80 | 811.0 / 842.2 | 20.45 / 21.81 | 18.40 | 1.74 / 2.13 / 2.28 |
| 41–50 | 598.0 | 46.88 | 855.3 / 873.3 | 21.23 / 22.62 | 19.08 | 1.88 / 2.19 / 2.34 |
| **51–60 (final ten)** | **637.3** | **49.52** | 803.2 / 826.5 | 20.13 / 21.42 | 18.10 | 1.71 / 2.08 / 2.24 |
| 59–60 | 627.9 | 49.32 | 818.8 / 829.1 | 20.21 / 21.62 | 18.19 | 1.74 / 2.01 / 2.25 |

- Integrity: 2,441 cycles (1,249,792 prefill and 78,112 decode tokens), all 60 minutes present, the cycle records
  reconcile with `block-sustained-total`, the longest gap between cycles 1.69 s (median cycle 1.47 s, none over 5 s).
  Memory: used 929,220,864 bytes and reserved 1,021,837,312 at every one of 61 samples (high water = used).
  Thermal: "fair" from minute 2 to the end. The reference kernel: TILED 1024³ 476.9 → 476.2 µs, SKINNY 1×4096×4096
  84.5 → 83.6 µs across the hour.
- **Stability (predeclared rule): not stable.** The last two ten-minute windows differ by 6.6% (prefill) and 5.6%
  (decode), over the 3% bound, and the minutes 41–60 Theil–Sen slope projects +7.1% and +7.6% over 20 minutes. The
  series is not drifting: it oscillates. Decode held 49–50 tok/s, fell to 46.4–47.8 for about ten minutes (minutes
  12–21 and 40–50; a shorter dip at minutes 4–5), and recovered within one to two minutes each time, about 28 minutes
  apart. Thermal state, memory and the
  reference kernel did not change with it; this run cannot say what did (the battery-charging state is a candidate the
  run did not control).
- Against step 5's 20 minutes (568.2 / 44.96), the first 20 minutes here ran 627.8 / 48.78 (+10% / +8%) with the same
  production code and command; the conditions differ (time of day, charge state), so the difference is reported, not
  attributed.
- Files: `soak/soak-minutes.csv`, `soak-windows.csv`, `soak-checks.json`, `soak-memory.csv`.

## 3. Dense FP16 selector at the 32-group boundary (Measured; fit Derived)

**Frozen before fitting** (23:23:57 UTC, `grids/SHA256SUMS`): old grid (164 cases), old seam (48), calibration (84),
fresh validation (82); validation inventory = old grid + old seam + fresh validation (294). Ten counterbalanced rounds,
the reference kernel every 24 cases. Every forced kernel and AUTO ran on the same seeded inputs; batched outputs are
checked now too. Each case also prints the step 5 estimator's pick (`perf-legacy`), so old and new estimators are
compared in one harness on the same measurements.

**The step 5 repair does not hold on fresh shapes.** Baseline production, Metal, after the hour's soak: 27 of 294 over
1.15 (max 2.296, p95 1.793): 25 fresh validation shapes and 2 old seam shapes (16×512 and 16×528, k = 4096, 1.72),
all with B transposed at 12–16 rows, where AUTO picked SMALL and SKINNY was 1.17–2.30× faster. The calibration grid, warm: 33 of 84 over on Metal (max 2.29) and on MoltenVK (max
2.17).

**Diagnosis (Derived, `fit/`).** At 1–16 rows with B transposed, one product:
- SMALL below full occupancy is latency-bound at about 0.025 k µs whatever n (n 8 to 1024): 0.55–0.67 of its estimate
  at k ≤ 4096 and 0.37–0.47 at k 8192–14336, so its long-k penalty is about four times too steep (1.1 at k = 14336,
  not 1.6). Full, it runs 1.5 rather than 2.15
  TFLOP/s (1.2–1.5× its estimate at n 4096–11008).
- SKINNY between 32 and 256 groups measured 0.75–1.2 of its small-n latency rule at k ≤ 4096 (1.6–1.7 at 8–16 rows
  and k = 14336, where SMALL is slower still), while the stream-with-fill formula put it at up to 4.4× that rule.
- SIMDGROUP_MATRIX's row-edge path at 16 rows becomes bandwidth-bound from about 64 column tiles (0.69–0.94 of TILED's
  estimate at n 5120–11008).

**Candidate C1** (`fit/candidate-c1.json`, frozen with `analysis/costs.py` by SHA-256 before the candidate ran), for one
product with B transposed (A not):
1. SKINNY: max(stream at the full rate, latency) below 256 groups (was below 32).
2. SMALL with ≤ 16 rows: 1.5 TFLOP/s, full from 76 groups, long-k penalty 1/65536 per unit of k beyond 4096.
3. SIMDGROUP_MATRIX below 64 rows: at least B streamed at 100 GB/s.

Batched products and ordinary B are unchanged. Fit set (step 5 archive, 752 observations, plus calibration): Metal 0 of
460 over 1.15 (max 1.09); MoltenVK 4 of 460 (max 1.335), all archived ordinary-B rows at 5–6 rows the change does not
touch (the fresh ordinary-B calibration cases score at most 1.065). The constants sit in a flat region: every
combination tried with SMALL rate 1.4–1.7e6, full 70–100 groups and k divisor 16384–65536, and a SIMDGROUP floor of
80–110 GB/s, gives the same fit-set result; the middle values were taken. The batched 16×16×256 case is why the change is limited to one product (SKINNY batched is latency-bound per
matrix; the legacy rule picks SMALL there correctly). The Java implementation picks the same kernel as the Python port on
all 588 validation observations.

**Validation, public AUTO on the candidate (`86f6118` + `b4504bf`):**

| Condition | Backend | Cases | Over 1.15 | Max | p95 | Step 5 estimator on the same runs: over / max |
|---|---|---|---|---|---|---|
| Warm (after JVM and kernel warm-up) | Metal | 294 | **0** | **1.136** | 1.019 | 26 / 2.290 |
| Warm | MoltenVK | 294 | **0** | **1.133** | 1.022 | 27 / 2.191 |
| Loaded (10-minute soak preload) | Metal | 294 | **0** | **1.140** | 1.018 | 26 / 2.304 |
| Loaded | MoltenVK | 294 | **1** (GATE_MISS) | **1.168** | 1.026 | 27 / 2.181 |
| Baseline production, loaded (after the hour) | Metal | 294 | 27 | 2.296 | 1.793 | (same picks) |

By group (warm): old grid 0/164 (max 1.136 Metal, 1.062 MoltenVK), old seam 0/48 (1.033, 1.133), fresh 0/82 (1.114,
1.129). The worst remaining cases are ordinary-B products of 3–5 rows where AUTO keeps SMALL and SKINNY is 1.11–1.14×
faster; C1 does not change them, and they are inside the gate. One MoltenVK reference reading (02:28 UTC, TILED 589 µs
against 487–490) marks a transient during the warm MoltenVK grid; the cases around it pass. Reference kernel elsewhere:
Metal TILED 475.2–477.7 µs and SKINNY 82.8–85.8 µs in every stage except two adjacent readings early in the loaded validation grid (03:36–03:37 UTC: TILED 480.1 and 484.4, SKINNY 87.2), the Metal cases around which pass; MoltenVK TILED 487–495 µs, SKINNY 90–93 µs.
**The loaded MoltenVK miss (GATE_MISS, kept):** `val-rowsB` 5×4352×4096, ordinary B, batch 1. AUTO picks SMALL
(361.4 µs GPU); forced SKINNY 309.4 µs, SMALL 363.1, TILED 543.5; paired wall regret 1.165; AUTO over forced SMALL 0.995,
so the pick, not harness overhead, is the cost. Warm, the same case scored 1.129 (SKINNY 320.6 µs): SMALL did not
slow down, SKINNY got 3.5% faster after the preload. It is the seam the paragraph above describes (ordinary-B, 3–5
rows, SMALL kept), which C1 deliberately does not touch (C1 changes only transposed-B single products), and the step 5
estimator misses it too (1.174). Loaded, Metal's worst case is the same shape (1.140, inside the gate). No repeat was
run and no refit was attempted; per the plan a further refit of the ordinary-B seam needs a fresh holdout frozen
first. By group (loaded): old grid 0/164 on both (max 1.042 Metal, 1.061 MoltenVK), old seam 0/48 (1.046, 1.130),
fresh 0/82 and 1/82 (1.140, 1.168).

Files: `selector/*-baseline*.csv`, `selector/*-candidate*.csv`, `selector/sentinels.csv`.

`GemmF16Test.costModelPicksTheMeasuredFastest` now also holds the 84 Metal calibration shapes: the 1.15.0 model misses 32
of them at the test's 1.2 bound, C1 none (0 of 240 overall, with and without the matrix kernel).

## 4. Quantized SKINNY at the 16-row boundary (Measured)

Harness `66b508b` (`-Dperf.only=qskinny`). Per case: AUTO, forced TILED, forced SKINNY (m ≤ 16) or composite SKINNY
arms (m > 16), and direct (unpackF16 into preallocated FP16 scratch, then GemmF16 AUTO). Composite plans run in one
encoder and one submission on aligned slices of A, C and the epilogue operands, with the packed weights shared at batch
stride 0: split `16+r`, `2x16+r`, and even `c x (m/c)` batches (`2x9`, `2x12`, `2x15`, `2x16`, `3x11`).

- **Precision checks before timing:** C bit for bit against the CPU reference for every exact arm (composites
  against SKINNY's own reference), the direct path's scratch equal to `Float.floatToFloat16` of the dequantized weights,
  direct's output equal to the dense reference over the rounded weights (bitwise for TILED/SMALL/SKINNY, within the
  documented rounding otherwise), 64-half NaN guards before and after C intact. Every arm passed in every case.
- Timing: 12 paired counterbalanced rounds, ramped to ≥ 20 ms; weights reused and rotated (> 256 MiB); FP16 C with
  the role's epilogues (Q/O none and residual; K/V none). Three decisions per case, each with one named comparator
  (§1 rule): direct vs existing (AUTO/TILED/SKINNY), best composite vs existing, and direct vs every exact arm.

**Seed 1616** (production `f8fb938`, 128 cases per backend; `qskinny/*-s1616.csv`), rotated weights:

| Format/role | m | Composite / best existing (Metal; MoltenVK) | Direct / every exact arm (Metal; MoltenVK) |
|---|---|---|---|
| Q4K/256 K/V (1024×4096) | 17 | 0.32; 0.27 | 1.85 keep; 1.17 keep |
| | 24 | 0.41; 0.35 | 1.42 keep; 0.90 direct |
| | 31–32 | 0.52–0.62; 0.46–0.51 | 1.14 keep / 0.94 direct; 0.63–0.71 direct |
| | 33 | 0.48; 0.37 | 1.30 keep; 0.96 inconclusive |
| Q6K/256 K/V | 14–16 | SKINNY/AUTO 0.35–0.40; 0.32–0.37 | keep (SKINNY) |
| | 17–33 | 0.45–0.85; 0.42–0.76 | keep at 17–24, direct at 31–32 (Metal); keep at 17, direct at 31–33 (MoltenVK) |
| Q4/32, Q8/32 Q/O (4096²) | 17–24 | 0.69–0.86; 0.71–0.85 | keep |
| | 31–33 | 1.07–1.31 keep | inconclusive (Metal); keep (MoltenVK) |
| Q6K/256 Q/O | 14–16 | SKINNY/AUTO 0.97–1.15; 1.00–1.17 | direct at 0.93–0.95 in 9 of 12 (Metal; the rest inconclusive at 0.95–0.98); direct 0.81–0.83 (MoltenVK) |
| | 17–33 | 1.18–2.08 keep | inconclusive, direct at 33 (Metal); keep (MoltenVK) |

**Frozen before the second seed** (`qskinny/FROZEN.md`, `frozen-decisions-s1616.csv`, hashed). **Seed 2718 at fresh M =
18, 23, 30, 47** (candidate production, 64 cases per backend; `*-s2718.csv`) agrees: K/V composites beat the existing
route at 18–30 on both backends (Q4K 0.27–0.51, Q6K 0.36–0.73) and at 47 for Q4K (0.79, 0.71); Q/O composites win at 18
(2x9, 0.61–0.67) on both backends; at 23 (16+7) only Q4 on Metal (0.92–0.94), the rest inconclusive; from 30 keep or
inconclusive. Q6K K/V at 47: composite keep or
inconclusive, direct 0.57–0.65. Q6K Q/O at 47: direct 0.92–0.94 on Metal (a challenger, as at 33), keep on MoltenVK.

**Whole stack** (`stack/*.csv`; 32-layer Q4K fixture, 12 matched rounds, every layer-0 stage checked; the seven actual
projection paths are printed in the suite). Mode 0 = today's public route (SKINNY to 16, TILED beyond); mode 4 = direct
from 17 for every role; mode 5 = mode 4 with K and V as composites up to 33 rows.

| Tokens | Direct (mode 4) / public, Metal | MoltenVK | Composite K/V (mode 5) / direct, Metal | MoltenVK |
|---|---|---|---|---|
| 15 | 1.002 (5/12) | 1.002 | 0.998 | 1.000 |
| 16 | 1.001 | 1.004 | 0.998 | 1.005 |
| 17 | **0.813** (12/12) | **0.797** | 0.964 (12/12) | 0.984 |
| 24 | 0.801 | 0.788 | 0.977 | 0.998 |
| 31 | 0.800 | 0.779 | 0.982 | 1.030 (3/12) |
| 32 | 0.791 | 0.785 | 1.008 | 1.023 (0/12) |
| 33 | 0.792 | 0.788 | 0.986 | 1.025 (0/12) |
| 63 | 0.778 | 0.819 | (same route) 1.017 | 1.001 |
| 64 | 0.676 | 0.819 | (same route) 1.011 | 1.002 |
| 512 | 0.416 | 0.667 | (same route) 0.995 | 1.007 |

The direct route reproduces step 5 (0.813 / 0.791 at 17) and holds from 17 to 512. The composite's product wins do not
survive the stack under the 5% rule: K/V is about 4% of a layer's projection FLOPs, so 0.3× on K/V saves at most a few percent, and on MoltenVK the composite costs 2–3% at 31–33. **Decision: no new short-prompt rule from the composite;
keep it experimental.** The Q6K exception at 14–16 is the narrow, exact-weight fix that survived (§4 → `b4504bf`): it
changes the reported algorithm and the dispatch together (`QuantizedGemm.algorithm`, used by `encode`), keeps the
4096² behaviour (13), and the block harness uses the same limit.

**Wider screen** (segment 4, `qskinny/ext-s1616.csv`; harness `66b508b` on the candidate `b4504bf`, seed 1616,
weights rotated, 12 paired rounds, the same precision checks before timing, all passing). Roles and formats the plan
lists beyond discovery: Q4K/256 Q/O 4096² (no epilogue and residual), up/gate 14336×4096 (none and gated SiLU), down
4096×14336 (residual), and K/V 1024×4096 in Q4M/32, Q4M/128 and Q5K/256; m = 16, 17, 24, 32, 33; 40 cases per backend.
Q6K beyond K/V, Q4M and Q5K Q/O/FFN, and m = 14–15 for these were not measured; their routing stays as it is.

| Decision | Metal | MoltenVK |
|---|---|---|
| Direct vs existing, 17–33 rows | challenger in all 32: Q/O 0.88–0.93, up/gate 0.73–0.76, down 0.87–0.92, Q4M/Q5K K/V 0.55–0.63 | challenger in all 32: Q/O 0.76–0.83, up/gate 0.85–0.87, down 0.90–0.92, K/V 0.32–0.43 |
| Direct vs SKINNY at 16 rows | keep for Q/O (1.12–1.13), down (1.21), K/V (1.25–1.35); up/gate inconclusive (1.02–1.03) | **challenger in 7 of 8**: Q/O 0.81–0.82, up/gate 0.72–0.73, down 0.87, Q4M/32 and Q5K K/V 0.89; Q4M/128 K/V inconclusive (0.96) |
| Best composite vs existing, 17–33 | K/V all formats 0.29–0.60; Q/O, up/gate and down only at 17 (16+1: 0.80–0.85), keep from 24 (1.10–1.56) except down at 24 inconclusive | K/V 0.27–0.54; Q/O 0.74–0.90 at 17–24, up/gate 0.85–0.87 at 17, down 0.68–0.77 at 17–24; keep beyond that (1.09–1.57: up/gate from 24, Q/O and down from 32) except down at 33 inconclusive |
| Direct vs every exact arm (composites included) | 15 of 32 change from challenger: K/V in all three formats at 17, 24, 33 → keep, at 32 → inconclusive; Q/O and down at 17 → keep | 13 of 32 change: K/V at 17 (and Q4M/128 at 33) → keep, others → inconclusive; down at 17–24 → keep; Q/O and up/gate at 17 → inconclusive |

So the direct route's product wins extend to every format and role screened, and the composite takes K/V from direct
(as with Q4K and Q6K) wherever it competes, while losing to TILED beyond 24 rows on the big roles. The one result that
contradicts current routing is **MoltenVK at exactly 16 rows**: direct beats today's SKINNY by 13–28% on Q4K Q/O,
up/gate and down (11% on Q4M/32 and Q5K/256 K/V; 12/12 rounds each), which the stack cannot show (its direct mode starts at 17; at 16 every mode runs the public route). It is
one seed and one row count, and Q4K K/V at 16 on MoltenVK went the other way (keep or inconclusive, 1.05–1.09, seed 1616 with reused and rotated weights; seed 2718 did not cover 16),
so it is an **investigate** item: seed 2718, m = 12–16, and a stack mode with direct from 16 on MoltenVK before any rule.
The changed decisions are in `qskinny/decision-changes-ext-s1616.csv`.

## 5. Decode (Measured; Derived where marked)

**M = 1 projection probe** (`-Dperf.only=decode1`, harness `66b508b`, production `f8fb938`; `decode/decode1.csv`). Q4K
packed weights rotating over > 256 MiB, 12 counterbalanced rounds, four real roles; arms: Q4K AUTO (SKINNY), a copy of the
packed bytes (stream control), FP16 SKINNY over the same number of bytes (n × k chosen to equal the packed size), and
unpackF16 alone. GPU median µs (GB/s of bytes read):

| Role (W) | Q4K SKINNY | Copy (read+write) | FP16 SKINNY, same bytes | unpackF16 only |
|---|---|---|---|---|
| Metal Q/O 4096×4096 (9.4 MB) | 30.6 (308) | 33.6 | 26.8 (353) | 129.1 |
| Metal K/V 1024×4096 (2.4 MB) | 12.8 (184) | 7.3 | 11.0 (215) | 36.1 |
| Metal up/gate 14336×4096 (33 MB) | 98.9 (334) | 128.3 | 100.8 (328) | 500.3 |
| Metal down 4096×14336 (33 MB) | 117.4 (282) | 128.6 | 84.7 (390) | 564.2 |
| MoltenVK Q/O | 45.2 (209) | 30.8 | 33.8 (279) | 169.7 |
| MoltenVK K/V | 19.3 (122) | 12.0 | 16.6 (142) | 49.8 |
| MoltenVK up/gate | 121.8 (271) | 132.7 | 108.1 (306) | 583.5 |
| MoltenVK down | 151.3 (218) | 134.4 | 94.2 (351) | 693.3 |

Derived, per token over 32 layers (2 Q/O + 2 K/V + 2 up/gate + 1 down): **Q4K projections 12.87 ms on Metal** (16.77 ms
MoltenVK), against 11.58 ms (13.16) for FP16 SKINNY reading the same bytes. So the Q4K decode kernel runs at 0.90× the
dense GEMV's speed on Metal (0.78× MoltenVK) for the same bytes. Most of the gap is one role: down (k = 14336), where Q4K
takes 1.39× FP16's time on Metal and 1.61× on MoltenVK, against 0.98–1.17× (Metal) and 1.13–1.34× (MoltenVK) for the
k = 4096 roles; down alone is 1.05 of the 1.29 ms Metal difference. That points at the long-k reduction, not unpack
arithmetic or bandwidth. Bytes per token / time: Q4K 305 GB/s, FP16 339 GB/s on Metal, 56–62% of this 40-core M4 Max's
nominal 546 GB/s (an idealized comparison); the copy control reads at about 260 GB/s while also writing. K/V (2.4 MB) is
latency-bound.

**The soak's token** (Measured, Metal, fixed 4K position): 20.50 ms wall p50, 18.42 GPU, wall − GPU 2.13 ms (step 5:
2.09). The stage timings from the soak's checked layer: projections (`qgemm.skinny`, 224 dispatches) 11.61 ms,
`attention.decode` 2.18, norms 0.96, `attention.combine` 0.31, rope 0.23, `kv.write` 0.13: 15.4 ms of stages against
18.4 ms of GPU time per token. Derived split of a 4K token: **projections ≈ 57–63% (11.6–12.9 ms), attention ≈ 12%, other
stages ≈ 6%, GPU time not covered by stage timestamps ≈ 15% (3.0 ms), host ≈ 10% (2.1 ms).** At 32K (step 5) attention grows to 11.9 ms and dominates.

**Next (Proposal), in order of measurable payoff:**
1. Down's long-k reduction: Q4K down takes 1.39× FP16 SKINNY over the same bytes (Metal); a split-k or two-level
   reduction for k > 4096 is a concrete, testable hypothesis (≈ 0.8 ms/token on Metal if down reached a 1.1 ratio).
2. The ≈ 3 ms of GPU time between stages and the 2.1 ms host gap: fewer dispatches per token (fusing norm and rope into
   neighbours; up and gate as one product sharing A) or command replay. Needs a fixture with on-GPU sampling,
   advancing positions, KV dependencies and end-of-sequence handling before any overlapped loop.
3. Attention at long context (step 5: +9.7 ms from 4K to 32K) — the largest term at 32K.

**llama.cpp on the same machine** (Measured; `llama/`). Model: the local Ollama blob
`sha256-667b0c19…a29` (hash verified in the queue), Meta Llama 3.1 8B Instruct, GGUF v3, file type 15 (Q4_K_M): Q4_K for
Q, K, O, gate, up and the embedding; V and down are 16 layers Q4_K and 16 Q6_K; output Q6_K. 32 layers, 4096 embedding,
14336 FFN, 32 heads, 8 KV heads. `llama-bench` build b1b770d90 (12359), ggml 1.0.0 Homebrew, backends BLAS + Metal,
all layers on the GPU (`-ngl -1` default), flash attention auto, f16 KV, batch 2048, ubatch 512, 12 threads; `-p 512
-n 128 -d 0,4096,32768 -r 3`. `-d` fills the KV cache to that depth before timing, so tg at `-d 4096` is decode at an
occupied 4K context. Mean ± sd of 3 repetitions:

| Test | Warm (after segment 2, 01:44 UTC) | After load (after the loaded grids) |
|---|---|---|
| pp512, depth 0 | 889.7 ± 1.7 | 879.2 ± 11.0 |
| tg128, depth 0 | 87.5 ± 0.2 | 87.9 ± 0.8 |
| pp512, depth 4096 | 549.0 ± 3.4 | 628.4 ± 7.7 |
| tg128, depth 4096 | 61.3 ± 9.8 | 78.2 ± 0.8 |
| pp512, depth 32768 | 184.6 ± 24.0 | 135.3 ± 18.8 |
| tg128, depth 32768 | 33.1 ± 2.5 | 27.9 ± 0.7 |

The two runs disagree by more than their repetition spread: at depth 4096 the later run is faster (pp +14%, tg +28%), at
32768 slower (pp −27%, tg −16%); depth 0 agrees within 1%. The warm 4K decode's ± 9.8 says one of its three repetitions
was slow. Nothing in the queue explains it (no competing GPU process at either start, thermal state fair in every sample of both runs, nominal once in the later); llama.cpp's long-context figures on this machine need more repetitions before they are used
as a target.

Not comparable as a model result: the DynamisGPU numbers come from the synthetic stack (all Q4K, one physical layer),
llama.cpp runs a real model with a heavier mix (Q6_K in half the V and down tensors) and its own attention. As a
same-machine reference only: llama.cpp decodes at an occupied 4K context at 61.3 tok/s warm (± 9.8 across its three
repetitions) and 78.2 (± 0.8) after load, against the synthetic stack's 48.7 in the soak, while reading more weight bytes per token. The matched comparison needs NNJava with identical weights and tokens, gated by
teacher-forced logits (non-finite counts, KL, top-1 agreement) before throughput; adapter work is not authorized here.

## 6. Opt-in direct FP16 reconstruction: API recommendation (Proposal)

The direct route is faster from 17 rows on both backends (stack 0.78–0.82× at 17–64 tokens, 0.42× / 0.67× at 512), but it
changes results: the weights are rounded to FP16 before the product, so outputs depend on prompt length (≤ 16 rows use
SKINNY's exact dequantization, ≥ 17 use rounded weights). It should be opt-in, not a default.

- **Shape:** `QuantizedGemm.Options.directFp16(int fromRows)` (default off), or a `Route.DIRECT_FP16` passed to
  `QuantizedGemm.create`; `algorithm(shape, w)` reports `UNPACK16+<dense algorithm>` and `encode` does exactly that, so the
  reported and dispatched paths cannot diverge.
- **Eligibility, per call:** the packed buffer and its version (a weight update or re-upload invalidates any cached
  reconstruction); every reconstructed value finite and within FP16 range — checked once per weight version on the
  GPU (unpackF16 already flags overflow) and refused otherwise (fallback to the exact path); input FP16 or BF16 as the
  dense path supports; output FP16/FP32; epilogues the dense kernels support (none, bias, ReLU/SiLU-gate, residual);
  `KitOptions.reproducible()` forces the exact path.
- **Scratch:** one FP16 scratch of `n × k` (112 MiB for 14336 × 4096) owned by the `QuantizedGemm` instance, allocated
  lazily; allocation failure falls back to the exact path, reported through the descriptor, never a silent wrong result.
  Exclusive lifetime: the scratch is in use from unpack to the end of the GEMM in the same command buffer; concurrent
  encoders on one instance must either serialize or each get a scratch (an instance-level lock, or a per-encoder pool
  with an in-flight fence before reuse).
- **Documented precision contract:** rounding is `Float.floatToFloat16` (round to nearest even) of the dequantized
  value, with FP16 subnormals kept and values beyond 65504 refused; the product then follows the dense algorithm's
  summation order and the output/epilogue contract. Results differ from the exact path by one FP16 rounding of each
  weight; tables of decisions are per device and backend (M4 Max, Metal and MoltenVK only).
- **Gate before any default:** model-quality evidence on a real model (teacher-forced logits as in §5), not this
  synthetic stack.

## 7. Conformance (Measured, final candidate `b4504bf`)

| Suite | Command | Status | Tests | Failures + errors | Skipped | Hardware classes that ran |
|---|---|---|---|---|---|---|
| Portable | `mvn -o -B clean verify` | PASS (exit 0) | 575 | 0 | 283 | none (all hardware classes skip, as expected) |
| Native Metal | `-Pmetal-native,metal-hardware test` | PASS | 575 | 0 | 166 | MetalComputeTest 49 (4 skipped), primitives Metal* 87 (15 skipped) |
| MoltenVK | `-Pvulkan-hardware`, MoltenVK ICD and SDK loader | PASS | 575 | 0 | 163 | VulkanComputeTest 52 (4), primitives Vulkan* 87 (15) |
| lavapipe | `sh scripts/test-lavapipe.sh` (Docker, eclipse-temurin:25-jdk-noble, Mesa llvmpipe, LLVM 20.1.2) | PASS | 186 | 0 | 19 | VulkanComputeTest 52 (4), primitives Vulkan* 87 (15) |
| Cross-backend | `-Pmetal-native,metal-hardware,vulkan-hardware -Dtest='CrossBackend*Test'` | PASS | 4 | 0 | 0 | CrossBackendTest 3, CrossBackendPrimitivesTest 1 |

The counts equal step 5's on every suite (575 / 283, 166, 163; lavapipe's step 5 subset 139 / 19; cross-backend), so
the candidate adds no skipped or missing class; the new `GemmF16Test` rows and Q6K tests run inside existing methods.
No kernel source or binary changed since `f8fb938` (the candidate is Java only); ShaderBuildTest (7) and
KernelManifestTest (3) pass in every Maven suite. The lavapipe script installs Mesa from Ubuntu's archive inside the
container, as in step 5. Files: `conformance/` (`conformance.txt`, `summary.csv` per module, `classes.csv`).

## 8. Run record

- Controller: `queue.py` in the run directory (in the evidence as `analysis/queue.py`), run as
  `caffeinate -i python3 scripts/with-benchmark-lock.py -- python3 queue.py --stages segN.json`. It refuses to run
  without the lock descriptor, checks for competing GPU work (Surefire booters, llama-bench, the Actions runner, a loaded
  Ollama model) before every stage, validates device markers, fresh Surefire XML, executed test counts and expected
  record counts, writes `manifest.jsonl` (start/end per attempt, revision, properties) and per-segment environment
  records, and logs thermal state once a minute.
- Segments: 1 baseline (precision, soak, loaded baseline grid, calibration; `c0f3b7b`), pilot (harness `66b508b`
  uncommitted, not evidence), 2 baseline (§4 seed 1616, decode1, llama-bench warm; `66b508b`), 3 candidate
  (`b4504bf`: precision, warm and loaded validation, §4 seed 2718, stack, llama-bench after load, conformance), 4
  candidate (§4 screen of further roles/formats).
- Stage outcomes: 50 attempts in `raw/index.csv`: 45 PASS, 4 FAILED (the two qskinny pilots, twice each, on the queue's log-pattern check only; not evidence), 1 INTERRUPTED (`metal-sentinel-loaded` attempt 1, see deviations); no stage INVALID or BLOCKED. GATE_MISS is a §3 result (loaded MoltenVK, 1 of 294), not a stage status. Interval overlap check over all attempts: none (`archive_raw.py`).
- Deviations (`deviations.md`): `llama-bench --help` once outside the lock during an idle stage (device init only); one
  segment-2 launch waited on its own shell's command text and was restarted before any stage ran; the qskinny pilots
  failed only their log-pattern check (the harness passed); the candidate unit tests ran under the lock between
  segments; one first attempt of the new Q6K test failed on the test's own shape and was corrected before the commit; in segment 3 the
  queue idled 20 minutes after the Metal preload (03:03–03:23) because an operator monitor's command text matched the
  contention check, so the loaded Metal sentinel's first attempt was stopped (INTERRUPTED) and the preload repeated as
  `metal-preload-soak-r2` immediately before the loaded Metal stages; the first preload is kept but conditions nothing.
