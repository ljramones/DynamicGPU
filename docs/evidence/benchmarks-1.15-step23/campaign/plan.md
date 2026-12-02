# Step 23 · Private question batching and model architecture screens

## Private questions on the 40-core M4 Max

Compare serial and packed private ingestion on the same resident Llama 3.1 8B Instruct Q4_K_M. Both arms use the Step 22 shared-prefix kernel for subsequent decode. Record time to four first full-vocabulary logits, all 24 positions per user, retrieval ranks, GPU submissions and leaf-page isolation. Repeat in a fresh JVM on an independent 32K document with uneven question lengths. Inspect strictly earlier and other-user state when one input changes. If both simultaneous experiments pass, check staggered arrival costs. Keep the work experimental.

## Released checkpoint comparison

Use the 128 prompts and scorer supplied by Astra with original SHA-256 `46e2a7bb60f108a8d500ace03742b7d102e92db7713caf5b5f83a0fee0bfbb96`. Rate direct and two-hop lookups separately. Pair success requires both fact-swapped answers to be correct. Compare stock Pythia, LoomPythia, and the released mHC control at 2.8B, then the same LoopFormer checkpoint at 2, 4, and 8 passes. A second, independently generated museum-pavilion probe freezes 96 prompts, 48 pairs and new answer labels before model output. Check in-context single-token encodability and finiteness. Use a fresh probe to check any apparent original-screen win before recommending a backend port.

For additional interpretation, a signed pair contrast uses the logits of only the two gold answers. Within each variant take the correct gold logit minus the swapped gold logit and average those two margins across the pair. The sign tests whether changing the facts moved the relative scores in the correct direction, even when another candidate won. It does not count as a correct answer. Report corrected and spoiled items and complete pairs on depth changes. Count experiments at the pair level; the two variants share their entire wording and vocabulary. These scores measure a forced choice on a small diagnostic, not free-form generation, training experiment, or inference speed.

## Mixture of Loops

Pin the official model source and paper configuration. Independently compare single-traversal continuation to a sufficiently deep reference under matched prompt conditions. Check current-position exclusion, prior-token access and future-token invariance. Distinguish random initialization checks, a separately trained small control, and any authors' trained weights. Scope timings to the engine, machine, dtype and cache implementation actually used. Interpret any differences in perplexity with held-out token counts and identically frozen weights and prompts.

The same OS lock used in Steps 5–22 serializes machine benchmarks. Keep source, freeze records, failed attempts, timing and quality ledgers, and a small review archive. No release routing changes in this study.
