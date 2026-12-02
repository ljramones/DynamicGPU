# Step 24 · What the released checkpoints actually answered

Loom retains a measurable advantage, and the new prose sets its present limit. It gave correct eight-token answers on both fact-swapped variants of 8/32 independent two-passage prose pairs, versus 0/32 for ordinary Pythia and 1/32 for mHC. Across the supplied locker and museum families, Loom completed all four renderings of 14/56 source pairs. Both comparator checkpoints completed 0/56 in all four. Keep the Loom reference prototype. These short tasks establish a checkpoint-specific retrieval advantage; most new prose pairs remained incomplete.

All three model checkpoints scored the same prompts with BF16 parameters on the 40-core M4 Max. Greedy decoding allowed eight new tokens or an earlier EOS. “Best of four” ranks the supplied answers. “First token” requires the gold answer token to be the unrestricted vocabulary argmax. “Generated” requires the continuation to assert a single correct answer under the frozen model-blind rubric. Both fact-swapped items must succeed to complete a pair.

| Model | Source | Fact order | Answer cue | Best of four | First token | Generated |
|---|---|---|---|---:|---:|---:|
| loom | kitchen | assignment-first | prose-question | 5/8 | 0/8 | 2/8 |
| loom | kitchen | inventory-first | prose-question | 2/8 | 0/8 | 1/8 |
| loom | locker | bindings first | cloze | 22/32 | 5/32 | 5/32 |
| loom | locker | bindings first | question | 26/32 | 0/32 | 16/32 |
| loom | locker | values first | cloze | 29/32 | 12/32 | 13/32 |
| loom | locker | values first | question | 26/32 | 0/32 | 21/32 |
| loom | museum | bindings first | cloze | 15/24 | 14/24 | 14/24 |
| loom | museum | bindings first | question | 15/24 | 0/24 | 15/24 |
| loom | museum | values first | cloze | 24/24 | 23/24 | 23/24 |
| loom | museum | values first | question | 24/24 | 0/24 | 22/24 |
| loom | workshop | assignment-first | prose-question | 1/8 | 0/8 | 1/8 |
| loom | workshop | inventory-first | prose-question | 3/8 | 0/8 | 4/8 |
| mhc | kitchen | assignment-first | prose-question | 2/8 | 0/8 | 0/8 |
| mhc | kitchen | inventory-first | prose-question | 1/8 | 0/8 | 1/8 |
| mhc | locker | bindings first | cloze | 6/32 | 1/32 | 1/32 |
| mhc | locker | bindings first | question | 6/32 | 0/32 | 4/32 |
| mhc | locker | values first | cloze | 2/32 | 2/32 | 2/32 |
| mhc | locker | values first | question | 1/32 | 0/32 | 0/32 |
| mhc | museum | bindings first | cloze | 9/24 | 9/24 | 9/24 |
| mhc | museum | bindings first | question | 8/24 | 0/24 | 5/24 |
| mhc | museum | values first | cloze | 2/24 | 2/24 | 2/24 |
| mhc | museum | values first | question | 3/24 | 0/24 | 2/24 |
| mhc | workshop | assignment-first | prose-question | 1/8 | 0/8 | 0/8 |
| mhc | workshop | inventory-first | prose-question | 0/8 | 0/8 | 0/8 |
| pythia | kitchen | assignment-first | prose-question | 1/8 | 0/8 | 0/8 |
| pythia | kitchen | inventory-first | prose-question | 0/8 | 0/8 | 0/8 |
| pythia | locker | bindings first | cloze | 2/32 | 0/32 | 0/32 |
| pythia | locker | bindings first | question | 0/32 | 0/32 | 0/32 |
| pythia | locker | values first | cloze | 0/32 | 0/32 | 0/32 |
| pythia | locker | values first | question | 0/32 | 0/32 | 0/32 |
| pythia | museum | bindings first | cloze | 4/24 | 2/24 | 2/24 |
| pythia | museum | bindings first | question | 1/24 | 0/24 | 3/24 |
| pythia | museum | values first | cloze | 1/24 | 0/24 | 0/24 |
| pythia | museum | values first | question | 0/24 | 0/24 | 0/24 |
| pythia | workshop | assignment-first | prose-question | 0/8 | 0/8 | 0/8 |
| pythia | workshop | inventory-first | prose-question | 0/8 | 0/8 | 0/8 |

## Robustness across prompt renderings

| Model | Source | Source pairs | Best of four, all versions | First token, all versions | Generated, all versions | Generated, any version |
|---|---|---:|---:|---:|---:|---:|
| loom | kitchen | 16 | 7 | 0 | 3 | 3 |
| pythia | kitchen | 16 | 1 | 0 | 0 | 0 |
| mhc | kitchen | 16 | 3 | 0 | 1 | 1 |
| loom | locker | 32 | 18 | 0 | 3 | 26 |
| pythia | locker | 32 | 0 | 0 | 0 | 0 |
| mhc | locker | 32 | 0 | 0 | 0 | 5 |
| loom | museum | 24 | 10 | 0 | 11 | 24 |
| pythia | museum | 24 | 0 | 0 | 0 | 3 |
| mhc | museum | 24 | 1 | 0 | 0 | 12 |
| loom | workshop | 16 | 4 | 0 | 5 | 5 |
| pythia | workshop | 16 | 0 | 0 | 0 | 0 |
| mhc | workshop | 16 | 1 | 0 | 0 | 0 |

In the 448 supplied texts, four versions of each of 112 source items give 56 independent source pairs across two families. Within-family comparisons retain original pair identity. The full table reports exactly which changes in cue, presentation order, or checkpoint fixed previously failed pairs or spoiled previously complete ones. [Paired comparisons](paired-changes.csv) · [Source pair robustness](source-robustness.csv)

## Which changes helped Loom greedy answers

| Comparison | Source and unchanged condition | Complete pairs corrected | Complete pairs spoiled |
|---|---|---:|---:|
| Cloze → question | locker, bindings first | 12 | 1 |
| Bindings first → values first | locker, cloze | 8 | 0 |
| Bindings first → values first | locker, question | 8 | 3 |
| Cloze → question | locker, values first | 11 | 3 |
| Cloze → question | museum, bindings first | 4 | 3 |
| Bindings first → values first | museum, cloze | 9 | 0 |
| Bindings first → values first | museum, question | 8 | 1 |
| Cloze → question | museum, values first | 1 | 2 |

## Reading past the first token

Loom’s unrestricted first token after the question cue completed 0/32 locker pairs in both fact orders under the exact lowercase token-ID criterion. Matching the first surface word case-insensitively recovered 16/32 binding-first and 21/32 values-first, the same as reading the full eight-token answer there. On museum questions the model often began with “The”. Case folding recovered zero complete pairs in either order, while reading the continuation recovered 15/24 and 22/24. These metrics distinguish formatting from the ability to supply the right answer. [Case normalization sensitivity](first-word-sensitivity.csv) · [Verbatim Step 23 controls](original-controls.csv)

The original museum controls mix first and second presentation orders. On those exact prompts Loom reproduced 21/24 unrestricted pairs, and eight-token answers also completed 21/24. On the original locker control the scores were 12/32 and 13/32, respectively.

## The “incorrect” continuations

On the 27 original locker questions where Loom’s first word was “incorrect”, eight-token continuations contained 2 gold assertions, 0 other assertions and 25 with no single asserted candidate under the rubric. This separates an eventual correct answer from a lead-in that never names one.

## Implementation checks

| Checkpoint | Step 23 forced + unrestricted controls | Largest four-candidate logit difference | Cache top match on short anchors | Largest cache/full-prefix logit difference |
|---|---:|---:|---:|---:|
| loom | 112/112 | 0.00000 | 12/12 | 0.13881 |
| pythia | 112/112 | 0.00000 | 12/12 | 0.93750 |
| mhc | 112/112 | 0.00000 | 12/12 | 0.12076 |

Model identity and gold were hidden for manual decisions on 103 distinct unresolved or candidate-free fragments. Identical fragments with the same entity context shared one decision. Two independently sealed readings agreed on all 103 distinct reviewed fragments covering 530 responses. Any mentioned intermediate was matched against the first-hop assignment with the final gold hidden. [Independent blind agreement](blind-agreement.json) Candidate scores, generated token IDs, raw decoded text and the blind decision ledger are archived. Generated-answer findings depend on the eight-token cap and the frozen rubric. The architecture comparison spans independently trained checkpoints. A single templated task does not establish general multi-passage reasoning.

All reported model outputs come from the pinned checkpoint runs. The Java numerical and performance experiment is a separate investigation. [Frozen scoring protocol](protocol.md) · [Item decisions](joined.jsonl) · [Model-blind adjudication](blind-decisions.json) · [Individual quality metrics](scores.csv)
