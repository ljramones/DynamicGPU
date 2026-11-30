# NNJava Step 20 review and Step 21 priorities

**Use DynamisGPU `e07420a8` as the M4 Max baseline.** The new exact-attention interval is 24,575–24,702 visible keys. The existing interval is 32,769–32,896. Starting from a 32,768-token prefix, the selected package uses exact attention for calls 1–128 and ordinary attention for calls 129–512. The Metal dispatch records confirm those decisions in all 32 layers.

## What the caller gets

| Workload on Llama 3.1 8B Instruct Q4_K_M | Evidence from complete public responses |
| --- | --- |
| 24K independent passage, 128 calls | The first matched run improved from 35.12 to 35.98 tok/s against llama.cpp at 40.12. The final 24K-only package saved 1.243 ms/token in four fresh pairs. Each pair saved between 1.04 and 1.44 ms/token. That averages 159 ms per response. |
| 32K original and independent passages, 512 calls | The Step 19 control, which uses the selected 32K policy, delivered 31.53 and 31.43 tok/s, or 86.9% and 86.4% of the matched native rates. The experimental extension reached 89.0% and 89.1% in the initial campaign. |
| 4K original passage, 128 calls | On the deployed 4K path, NNJava achieved 57.85 tok/s versus 69.40 in the 4K-only schedule, and 52.24 versus 59.61 under mixed depth. The respective savings needed to reach 90% were 1.276 and 0.504 ms/token. Both engines slowed under mixed depth. |

At 24K the 89.7% native share belongs to the initial three-engine comparison. The fresh 24K-only package confirmation used two NNJava arms and independently established the gain. All five selected-revision conformance profiles passed. The timing and numerical evidence applies to the tested checkpoint, prompts, batch size and 40-core M4 Max.

## Why the 32K extension deserves one controlled experiment

In the initial runs, extending exact attention saved 1.007 and 1.205 ms/token over newly eligible calls 129–512. In fresh confirmation the independent prompt saved 1.556 ms/token and won four of four. The original prompt saved only 0.041 ms/token in that window, won two of four, and took 149 ms longer over the complete response.

On the original prompt the first 128 calls used identical routes in both arms, yet the candidate averaged 1.284 ms/token slower there. In one pair that difference was 4.851 ms/token. Subtracting each pair’s first-window difference from its late-window difference gives a mean adjusted saving of 1.326 ms/token, with individual values from −3.367 to +4.722. This explains why the original confirmation leaves a question open. Its absolute timing criterion still failed. The data do not identify the source of the variation.

Numerically the extension reproduced every stock vector. The independent prompt’s one top-token disagreement with llama.cpp at position 33,048 was already present in stock. Both NNJava routes chose token 832, native chose 439, and all 513 positions passed the frozen cross-engine criteria.

## Step 21

1. **Resolve the 32K question with the existing shader.** Switch only late-window eligibility inside one resident graph. Reuse the same weights, KV page pool, buffers and warmed pipelines. Restore the identical prefix before each uninterrupted 512-call trajectory. Counterbalance the two routes in two fresh JVMs on both prompts. Add blinded pairs in which both settings use the deployed route to estimate normal timing spread. Make unadjusted calls 129–512 the primary measure, and also report complete responses, each 128-call window and the unchanged first window. Verify the actual routes outside timing. If the same-graph result passes the existing timing and logits criteria, require fresh packaged confirmation on both prompts before broadening the default. If the gain remains inconsistent, close this extension on the current hardware and package.
2. **Put the next 4K implementation effort into the main attention dispatch.** It took 2.691 ms/token versus native’s 1.619. The combine stage took 0.333 versus 0.141. First test the existing exact 256-key shader behind a benchmark-only selector at 4,097–4,224 visible keys. Each call has 16 full 256-key partitions and one partial partition. Keep the split width, KV layout, reduction order and full-logit readback fixed. Step 20’s 4K run selected ordinary attention. Use a 4K-only schedule for the primary caller-time comparison, then a mixed-depth confirmation. A 10% main-dispatch saving would be about 0.27 ms/token if it all reached the caller.
3. **If the existing shader gives little 4K benefit, test workgroup parallelism.** At fixed 256-key splits, compare one workgroup handling four query heads per KV head with two workgroups handling two query heads each. That would increase the main grid from 136 to 272 workgroups per layer and could increase repeated KV reads. Preserve each head’s sum order and the existing combine layout. Measure both stages and the whole response. Keep constant-page indexing on the backlog until these comparisons settle which change can reach the caller.

## Evidence checked

I verified the supplied ZIP digest, all 471 entries in the top-level manifest and the nested manifests. I recalculated the initial response rates and confirmation effects from response and per-call timings, checked the full-vector digests and the selected package’s live dispatch records, and checked all five selected-source conformance receipts. The supplied laptop run provided the GPU timings. Its 512-token trajectories measured continuous warmed responses on this machine.
