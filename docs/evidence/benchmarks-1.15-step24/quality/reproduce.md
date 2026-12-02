# Reproduce the Step 24 answer-quality measurements

## Source artifacts

The supplied question packet is included unchanged. The `assets` subdirectory contains one exact Hugging Face revision and object digest per checkpoint file. The first-token controls are the accepted screen and held-out predictions from Step 23. The M4 run used that study's existing local checkpoints and its PyTorch 2.11/Transformers 5.19 environment. Input metadata in each accepted attempt records the runtime arguments and input file hashes. Only evaluated model code is loaded, from the three pinned local snapshots.

The study used three directories under `/private/tmp`. They contain the prior checkpoint study (`step23-arch`), the Step 24 shared campaign and independent prose (`step24`), and this quality experiment (`step24-quality`). The prior M4 host retains the snapshots under the local Step 23 raw evidence. The report ZIP omits the checkpoint tensors. The prior study also retains the 96-prompt museum fixture, used to verify the verbatim Step 23 controls.

## Recompute answer scores

The compact packet contains the 1,536 recorded responses, paired inputs, eight-token generations, and blind decisions. Supply the Step 23 inputs and the directory structure above. `python3 -B analysis.py` rebuilds the joined output, cell counts, source-level robustness and paired corrections/spoilage. The separate `independent.py` uses the pinned tokenizers, validates every decoded continuation, and recomputes pair counts by its source pair. `review.py` generates the component review packet and checks its file hashes.

To reassess the judgment of open text, `blind.py` extracts unresolved distinct fragments before joining to model identity or gold. `judge.py show 1 30` displays them in hash-randomized order. The frozen primary labels are in `blind-decisions.json`. An alternative policy belongs in a separate analysis with its own labels and rubric.

## Regenerate model outputs

Queue the quality worker for `loom`, `pythia` and `mhc` one at a time with the campaign runner. It passes its locked file descriptor to this component's `run.py`, which verifies frozen sources and checkpoint files, configures offline loading and disables automatic MPS fallback. The evaluator opens a new checkpoint-specific attempt and never overwrites previous predictions. Absolute path fields in the archived `latest.json` identify the original host attempts.
