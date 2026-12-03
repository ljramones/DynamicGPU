# Step 22 · Cumulative decode, selective KV reads, and shared-prefix attention

## Scope

Use the existing Step 21 qualified M4 Max package and pin the llama.cpp binary, GGUF, token IDs, and cache depth per comparison. Keep all experiments isolated from the library releases. Ordinary synchronous decode returns all 128,256 vocabulary scores. An approximate attention experiment and a batched primitive measurement have separate accuracy and timing scopes.

## Hardware schedule

All GPU stages run sequentially through one controller holding the canonical DynamisGPU benchmark lock. Record the submitted command, script digest, log, start/end time and exit status for every attempt. A failed attempt keeps its receipt and log. Fix the cause and register a new stage. Run the expensive CPU readback analysis after the ordinary timing runs. Preserve machine-local raw captures and provide a small separate review archive.

## Three questions

1. How much faster is the selected package than the first matched real-checkpoint implementation? Use the original 4K prompt and 128 advancing calls. For the original and independent 32K prompts, compare all three engines over 512 calls. Use the same matched control and interleave arms. Report paired milliseconds, complete response duration, throughput, native share and per-position numerical checks. Repeated responses share the resident process triplet within each fixture.
2. Can conservative summaries of old KV pages avoid enough reads to warrant a Metal implementation? Collect real post-RoPE Q/K and V across the layers. Replay sampled decode positions on both 32K prompts and an early-fact retrieval fixture. Account for shared KV heads and metadata. Report actual FP16 dense replay accuracy, the accuracy criterion, the fraction of bytes retained and the assumptions used in translating it to a bandwidth estimate. A replay cannot establish device throughput or model-level safety of an approximation.
3. Can four simultaneous query streams benefit from reading the common 32K prefix together? Compare the existing batched primitive and the prototype using identical physical pages, independent private suffixes, two seeded layouts, alternating order and a CPU oracle. Include single-request and unrelated-prefix fallback controls. Report complete synchronous primitive wall time and GPU time separately. Prefix prefill, token generation and time to first model token require an end-to-end multi-session integration.

These results scope the next engineering decision. An experimental win may justify that integration, while a weak access bound may close the tested page-summary design. Retain the exact Step 21 package as the production baseline throughout.
