# Step 6 evidence

Report: [../../benchmarks-1.15-step6.md](../../benchmarks-1.15-step6.md). Full attempts (Maven logs, Surefire XML,
thermal logs, manifest) stay outside the repository in `DynamisGPU-step6-runs/run-20261126/`; `raw/index.csv` lists
every attempt with its status, interval, revision and the SHA-256 of its Surefire XML, and `raw/*.lines.gz` hold the
machine-readable lines (raw rounds, perf rows, picks, checks) of each.

| Path | Contents |
|---|---|
| `routing-matrix-corrected.csv`, `validation-matrix-corrected.csv` | §1: step 5 routing and validation rescored with one comparator per case |
| `routing-delta.csv`, `validation-delta.csv` | §1: decisions that changed (7 and 0) |
| `soak/` | §2: per-minute series, windows, stability and integrity checks, memory series |
| `grids/` | §3: the frozen shape lists (`SHA256SUMS`, `FROZEN_AT`) |
| `fit/` | §3: candidate C1, its fit result, and the hashes frozen before the candidate ran |
| `selector/` | §3: per-case regret tables and summaries, baseline and candidate, warm and loaded; `sentinels.csv` (reference kernel, every stage) |
| `qskinny/` | §4: per-case three-way decisions (seeds 1616 and 2718, and the wider screen), the frozen seed-1616 decisions, the decisions that changed with SKINNY as comparator |
| `stack/` | §4: 32-layer stack, paired ratios per token count |
| `decode/` | §5: M = 1 attribution per role and per token |
| `llama/` | §5: llama-bench JSONL (warm and after load), the model's header and tensor mix |
| `conformance/` | §7: per-suite counts and exit status |
| `run/` | the queue's stage files (paths as `$HOME`) and `deviations.md` |
| `analysis/` | every script used; `queue.py` is the controller |

Scripts (Python 3, standard library; run with `-I` from this directory or with paths):

- `route6.py [--selftest]`: §1 scorer and its raw-CSV reader; `delta.py` writes the deltas.
- `soak6.py SUITE.xml OUT [--minutes=60]`: §2 windows; the stability rule is in its docstring, written before the soak.
- `selector6.py SUITE.xml PREFIX`: §3 regret = median AUTO GPU / lowest median forced GPU, with the step 5 estimator's
  pick scored on the same measurements.
- `costs.py`: Python port of `GemmF16.Costs` (matches all 752 step 5 picks and, for C1, all 588 candidate validation
  picks); `fitdata.py` loads the fit set.
- `qs6.py OUT.csv FILE...`: §4 decisions; `stack6.py`: §4 stack; `sentinel6.py`: reference kernel readings.
- `archive_raw.py RUN OUT`: builds `raw/` and checks that no two stage intervals overlap.
- `conf6.py RUN OUT`: §7 conformance counts per module and hardware class from the queue's logs.
- `gguf_info.py MODEL`: GGUF header and tensor mix.

Labels in the report: Measured (here), Derived (computed by these scripts), Proposal (not implemented).
