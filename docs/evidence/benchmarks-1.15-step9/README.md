# Reproducing Step 9

Step 9 uses the production selector from `0d7c7f5`. The Q6K grid adds residuals to the existing hardware test and changes no kernels. The fixed-position experiment applies a diagnostic patch to a separate copy of the runtime. The advancing-position experiment runs on the stock runtime. All timings use the 40-core M4 Max and the original Metal bridge.

## Hardware

The serial launcher uses JDK 25, an offline Maven repository with DynamisGPU's dependencies, native Metal, the configured MoltenVK SDK and lavapipe. Use separate clean worktrees under a new run directory, one named `grid` at the revision reported in the grid stages, and a second named `clean` at the revision reported in the moving and conformance stages. For `diagnostic`, start from the harness revision documented in the report, apply the checked-in `instrumentation/metal-host.patch` and commit that overlay within the diagnostic worktree. The marker file beside each worktree is named after the worktree plus `.ready` and contains its full revision from `git rev-parse HEAD`. The optional fourth checkout is named `lifetime`. It holds the separate KV-cache fix and its native regression at `f379e1e`, also supplied as a patch under `lifetime/`. The fixed-workload clocks are applied only in `diagnostic`. Set `RUN` to the new output directory.

```sh
/usr/bin/caffeinate -i python3 scripts/with-benchmark-lock.py -- python3 -B docs/evidence/benchmarks-1.15-step9/run.py --out "$RUN"
```

For each benchmark the launcher requires Maven exit status zero, a fresh Surefire report, an executed hardware test and the completion records. The M4 Max stages run serially. A source-specific successful stage can be resumed from the same run directory. The manifest contains a record for each attempt. The stock-runtime conformance jobs include portable verification, native Metal, MoltenVK, Metal/Vulkan cross-backend tests and lavapipe. The three focused lifetime jobs use the separately pinned fix.

## Q6K grid

The 40 cases in `grids/q6k.csv` were frozen before the run. Batch four crosses widths 1,025 and 1,151, K of 4,096, 6,144 and 8,192, both activation types, and both output types. All use 16 activation rows and share packed Q6K weights. The other 16 cases use K=6,144 and the width just below or above the 3,200- or 1,600-column cutoff at batches one and two. Each measures the identity and fused residual epilogues on the same rotation of inputs. The forced kernels match their fixed-order CPU references on complete sampled rows. The public result matches its selected forced route across the full output buffer.

The CSVs report per-product timings within repeated dispatches. A paired forced-arm median at most 0.95 with at least ten wins out of twelve qualifies as a SKINNY win. At least 1.05 with at most two wins qualifies as a loss. The measurements characterize existing choices. The grid contains no newly fitted selector constants.

## Analysis

Use `archive.py "$RUN"` to extract raw records from the fresh XML and verify serial stage times and conformance. The archived records can also be rescored without hardware. `review_step8.py` reconstructs the original paired means from the Step 8 archive. `score_q6k.py` accepts a hardware XML or archived text file, the backend identifier (`METAL` or `VULKAN`), and an output CSV path. See the report for host and moving-run measurement definitions and the instrumentation notes for the precise nesting of clocks.

To verify the evidence in either the repository or the unzipped review package, run the following from its root. It verifies the artifact manifest and rebuilds every result CSV in a temporary directory from the archived rounds. Python 3.10 or newer is required.

```sh
python3 -B docs/evidence/benchmarks-1.15-step9/verify.py
```

[Diagnostic timing scopes](instrumentation/README.md) · [Step 9 report](../../benchmarks-1.15-step9.md)
