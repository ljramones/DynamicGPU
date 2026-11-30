# Step 23 · Released model architecture screen

The M4 Max ran the public checkpoints on the frozen forced-choice lookup tasks. One independent unpadded prompt per forward pass, BF16 parameters, all final-position logits checked for finiteness, all four scores plus unrestricted top token retained. The packet’s oracle answered all 128 and the constant red baseline scored 32/128 with no complete pairs. Checkpoint trials measure answer quality. They do not reproduce authors’ training or throughput experiments.

## Astra’s frozen 128-item probe

| Checkpoint | Direct items | Direct complete pairs | Two-hop items | Two-hop complete pairs | Tied best scores, first / second task |
|---|---:|---:|---:|---:|---:|
| pythia | 55/64 | 24/32 | 19/64 | 0/32 | 2 / 3 |
| loom | 64/64 | 32/32 | 61/64 | 29/32 | 0 / 0 |
| mhc | 60/64 | 29/32 | 19/64 | 2/32 | 0 / 0 |
| loop2 | 16/64 | 0/32 | 16/64 | 0/32 | 0 / 0 |
| loop4 | 16/64 | 0/32 | 16/64 | 0/32 | 0 / 0 |
| loop8 | 16/64 | 0/32 | 16/64 | 0/32 | 0 / 0 |

| Compared checkpoint or passes | Task | Pairs corrected / spoiled | Items corrected / spoiled |
|---|---|---:|---:|
| pythia → loom | direct | 8 / 0 | 9 / 0 |
| pythia → loom | two_hop | 29 / 0 | 42 / 0 |
| mhc → loom | direct | 3 / 0 | 4 / 0 |
| mhc → loom | two_hop | 27 / 0 | 42 / 0 |
| pythia → mhc | direct | 6 / 1 | 7 / 2 |
| pythia → mhc | two_hop | 2 / 0 | 9 / 9 |
| loop2 → loop4 | direct | 0 / 0 | 0 / 0 |
| loop2 → loop4 | two_hop | 0 / 0 | 0 / 0 |
| loop4 → loop8 | direct | 0 / 0 | 0 / 0 |
| loop4 → loop8 | two_hop | 0 / 0 | 0 / 0 |
| loop2 → loop8 | direct | 0 / 0 | 0 / 0 |
| loop2 → loop8 | two_hop | 0 / 0 | 0 / 0 |

Pythia-family checkpoints had identical prompt and four completion token IDs on each item: True.

## Independent 96-item museum lookup

| Checkpoint | Direct items | Direct complete pairs | Two-hop items | Two-hop complete pairs | Tied best scores, first / second task |
|---|---:|---:|---:|---:|---:|
| pythia | 34/48 | 15/24 | 22/48 | 5/24 | 2 / 0 |
| loom | 48/48 | 24/24 | 44/48 | 22/24 | 0 / 0 |
| mhc | 39/48 | 19/24 | 24/48 | 5/24 | 0 / 0 |

| Compared checkpoint or passes | Task | Pairs corrected / spoiled | Items corrected / spoiled |
|---|---|---:|---:|
| pythia → loom | direct | 9 / 0 | 14 / 0 |
| pythia → loom | two_hop | 17 / 0 | 22 / 0 |
| mhc → loom | direct | 5 / 0 | 9 / 0 |
| mhc → loom | two_hop | 17 / 0 | 21 / 1 |
| pythia → mhc | direct | 6 / 2 | 9 / 4 |
| pythia → mhc | two_hop | 3 / 3 | 9 / 7 |

Pythia-family checkpoints had identical prompt and four completion token IDs on each item: True.

## Post-screen LoopFormer calibration (64 items)

| Checkpoint | Immediate repetition items | Immediate repetition complete pairs | Literal one-hop binding items | Literal one-hop binding complete pairs | Tied best scores, first / second task |
|---|---:|---:|---:|---:|---:|
| loop2 | 12/32 | 2/16 | 8/32 | 0/16 | 0 / 0 |
| loop4 | 30/32 | 15/16 | 21/32 | 7/16 | 0 / 1 |
| loop8 | 31/32 | 15/16 | 18/32 | 6/16 | 1 / 1 |

| Compared checkpoint or passes | Task | Pairs corrected / spoiled | Items corrected / spoiled |
|---|---|---:|---:|
| loop2 → loop4 | repetition | 13 / 0 | 18 / 0 |
| loop2 → loop4 | literal binding | 7 / 0 | 13 / 0 |
| loop4 → loop8 | repetition | 0 / 0 | 1 / 0 |
| loop4 → loop8 | literal binding | 1 / 2 | 2 / 5 |
| loop2 → loop8 | repetition | 13 / 0 | 19 / 0 |
| loop2 → loop8 | literal binding | 6 / 0 | 12 / 2 |

This post-screen calibration uses immediate repetition and literal one-hop binding. It was designed after every original LoopFormer budget picked red on every item. These data measure behavior on easier inputs.

## Implementation and numerical checks

The first Loom MPS run failed on the stock rectangular attention operation. A 100-wide query/key attention with 80-wide values returned 100 channels. The isolated adapter adds exactly 20 zero value channels, applies the authors’ unchanged mask, scale and strict-causal function, then takes the first 80 channels. The unmodified CPU model and an independent eager FP64 attention reference are retained as controls. Details of cross-backend anchor logits and margins are in the per-attempt records. The released weights were never edited.

## Interpretation

A complete counterfactual pair requires both answers to follow the changed association. A model that repeats one color across a pair can get one item right. Item and pair-level changes are provided for every comparison. The Pythia group compares separately trained checkpoints, so gaps can reflect more than the intervention that defines the architecture. The three LoopFormer budgets run the same state dictionary with a uniform total step size of one. A larger budget can both fix and spoil answers.

The GPU executes model-author-provided math; on the reference MPS paths Loom and mHC compute vocabulary projections in FP32 from BF16 operands. Standard Pythia and LoopFormer retain their released forward behavior. There was no generation, token sampling, native Java port or calibrated latency benchmark. The small, templated probes restrict generalization. [LoomFormer](https://github.com/Caiyun-AI/LoomFormer) · [Released LoopFormer model](https://huggingface.co/armenjeddi/LoopFormer-3block-8iterations)

## Converter and checkpoint controls

On screen, unmodified CPU and adapted MPS had the same color choice at 8/8 anchor prompts. The largest observed absolute shift in a candidate logit was 0.07215. Across four seeded attention fixtures, the maximum absolute difference from the FP64 reference was 0.00768. The CPU controls use the original weights, model class, mask and rectangular value dimension.
On held, unmodified CPU and adapted MPS had the same color choice at 8/8 anchor prompts. The largest observed absolute shift in a candidate logit was 0.09902. Across four seeded attention fixtures, the maximum absolute difference from the FP64 reference was 0.00768. The CPU controls use the original weights, model class, mask and rectangular value dimension.

## Decisions from this campaign

On the frozen locker/parcel task, Loom completed 29/32 two-hop pairs, ordinary Pythia completed 0, and the parameter-matched mHC model completed 2.
On the independent museum task, Loom completed 22/24 two-hop pairs, ordinary Pythia completed 5, and the parameter-matched mHC model completed 5.

LoopFormer selected red on every frozen item at every pass budget. The follow-up calibration was designed after this observation. Its one-binding probe can distinguish depth budgets; it cannot establish an advantage for multi-hop reasoning. The architecture decision should rest on the unchanged original and independent fixtures, with graded calibration labeled separately.

The per-item unrestricted next-token ID and decoded text are additional controls. For example, on the original Loom direct task all four-choice labels were right, but only seven were the unrestricted top token. Any model-selection decision here concerns the specified readout. Test scaffolded generation or full answer strings directly before extending the claim to free-form question answering.
