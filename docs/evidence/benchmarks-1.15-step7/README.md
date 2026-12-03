# Reproducing Step 7

The experiment starts from DynamisGPU production commit `44e554c`. The Java probes are opt-in tests. The optional Metal bridge and shuffle shader are diagnostic derivatives in the instrumentation directory. Initialize the grid files and frozen checksums before measuring. Use an M4 Max on AC for comparisons with the archived Apple numbers and allow one GPU benchmark process at a time.

1. Build the two local diagnostic files from the commands in [instrumentation/README.md](instrumentation/README.md). Check each command’s exit status. Verify the two `grids/SHA256SUMS` entries.
2. Run the existing precision gate on Metal and MoltenVK with the Step 5 launcher. Its two suite results for this run are in `environment.json`.
3. Run the queue under the shared lock. The output directory stores the per-stage Maven logs, fresh XML and thermal samples. The queue can resume verified stages or rerun selected stages with `--only`. Use a new output directory for an independent repetition.

```sh
/usr/bin/caffeinate -i python3 scripts/with-benchmark-lock.py -- python3 -B docs/evidence/benchmarks-1.15-step7/run.py --out "$RUN"
```

4. Run the scorers on completed suites. The stack scorer accepts five paths in the form `stage=/path/to/suite.xml` and an output CSV. The grid scorer accepts one XML, its task (`sealed` or `qboundary`), the output folder and `--backend METAL` or `--backend VULKAN`. The profile scorer accepts `--out` and the XML paths for `metal-token`, `metal-down` and `vulkan-down`. The scorers check round completeness, and the probes check algorithm selections and numerical agreements.
5. Run `python3 docs/evidence/benchmarks-1.15-step7/archive.py "$RUN"` to export raw observation lines and conformance summaries and check stage intervals. `raw/manifest.jsonl` identifies the command, outcome and source XML digest for each attempt. Frozen data and affected cases are recorded in [grids/FREEZE.md](grids/FREEZE.md).

The stack statistics use caller wall time. Dense selection regret uses the GPU-time medians of public AUTO and the fastest eligible forced kernel. Q6K comparisons additionally use paired wall-time ratios and win counts. The projection experiment compares matched graph shapes, epilogues and full outputs. A token trace measures a whole submitted 32-layer forward with its input upload. The Metal trace exports both the ordinary duration and the duration of the paired profiled run, plus calibrated per-dispatch intervals. See the [report](../../benchmarks-1.15-step7.md) for the scope of each inference.
