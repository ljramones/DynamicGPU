# Reproducing Step 8

The evidence covers two experiments on one Apple M4 Max. The Q6K grids measure short matrix products on Metal and MoltenVK. The Metal token experiment measures completed, synchronous decode at a fixed 4K position on the ordinary command queue.

## Inputs and source revisions

The baseline is Step 7 commit `a6508f5`. The runnable host timing harness is `e730d65`. Its first prototype at `7087054` was rejected by the recording API before timing. The first selector candidate is `bc35b03`. The narrower selector is `4881787`. Each stage in `raw/manifest.jsonl` carries its exact source revision. The archive contains device, power and runtime metadata in `environment.json`. The launcher expects the repository's JDK 25, populated offline Maven dependencies, Metal toolchain, MoltenVK SDK and lavapipe installation. Each experiment uses the production shaders and the stock native bridge.

The calibration and first validation grids share zero shapes. The confirmation grid has 24 shapes disjoint from all prior grids and one labeled repeat of the rejected batch-four case. Among the 84 validation shapes, 83 have no exact match in the Step 7 grid and one repeats the reported 1,025-column regression with BF16 input. The selector gate is in [grids/Q6K-freeze.md](grids/Q6K-freeze.md).

## Hardware queue

Run from a DynamisGPU checkout with the Step 8 files. Give each run its own output directory. Inside that directory create separate, clean checkouts called `baseline`, `host`, `candidate` and `release` for the baseline, corrected host probe, original selector and narrowed selector, respectively. Write the full output of each checkout's `git rev-parse HEAD` to a sibling file using the checkout name plus `.ready`, for example `release.ready`. The launcher checks the revision and tracked source state before executing each stage. During the original experiment the candidate marker was created after calibration and before validation. The narrowed selector was frozen after the first holdout and before confirmation. For reproduction, all four revisions can be set in advance.

```sh
/usr/bin/caffeinate -i python3 scripts/with-benchmark-lock.py -- python3 -B docs/evidence/benchmarks-1.15-step8/run.py --out "$RUN"
```

The launcher serializes calibration, the ten-minute decode experiment, both rounds of validation and five conformance jobs on the final source tree. Each benchmark requires a successful Maven exit, fresh Surefire XML, an executed hardware test and the completion records. Completed stages can resume in the same directory. Use a new directory to repeat the experiment. The coverage of each conformance profile, including its configured skips, is in the archived test totals.

## Run history

The initial replay attempt at `7087054` failed at record creation. Its error log is in `raw/metal-host.1.failure.txt`, and the attempt contributed zero sustained tokens. The corrected host experiment is attempt 2. The first selector remained frozen through both validation suites. Its four-batch loss retired that candidate before conformance. The queue's revision guard stopped the first segment after the in-progress Vulkan validation completed. The resumed queue reused those passing stages, ran the corrected host probe, then confirmed and tested the narrowed selector. The ledger records every Maven attempt, including the rejected host probe, with non-overlapping intervals.

## Recalculate the tables

From the repository root, archive a completed queue and run the scorers. The supplied raw observation files are sufficient to repeat scoring without hardware. The example uses the archived host attempt number. A fresh run of the corrected harness starts at attempt 1.

```sh
E=docs/evidence/benchmarks-1.15-step8
python3 "$E/archive.py" "$RUN"
python3 "$E/analyze_host.py" --history --min-seconds 600 --out "$RUN/rescore" "$E/raw/metal-host.2.txt.gz"
for dataset in calibration validation confirmation; do
    python3 "$E/analysis/q6k.py" "$E/raw/metal-$dataset.1.txt.gz" "$dataset" METAL "$RUN/rescore/metal-$dataset.csv"
    python3 "$E/analysis/q6k.py" "$E/raw/vulkan-$dataset.1.txt.gz" "$dataset" VULKAN "$RUN/rescore/vulkan-$dataset.csv"
done
```

Q6K timings divide repeated dispatches on a single submission by the repetition count. Each reported microsecond saving is therefore per product at the measured throughput. Step 8 times patched public AUTO directly. Its comparison with the old selector on held-out shapes is a matched forced timing of the algorithm the old selector would have chosen. The calibration grid separately times the actual old AUTO. Input and output types are paired as FP16 to FP16 and BF16 to FP32, with packed Q6K weights and no epilogue.

The host CSVs report milliseconds per completed token. In each quartet all four arms use the same input upload, KV history, dispatches, one submission and one wait. The ordinary fresh control reads the start and completion clocks. Ordinary fresh-trace also reads the intermediate host clocks. The other two arms use the same mapped error reports and full clocks, one freshly encoded and one replayed. They both check all 64 reports after await, inside the wall-time interval. The fresh/replay comparison is between these two matched arms. Each passed a deliberate invalid-position test detecting all 64 errors followed by a valid token clearing them. GPU duration comes from the stock submission after completion. A saving is a paired difference within a quartet. The p99 of those differences and the difference of two arms' p99s answer different questions and are labeled separately.
