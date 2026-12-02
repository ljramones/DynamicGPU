# Directive: an independent optimization review of 1.10.1 and 1.11.0

For: the agent reviewing this work (Codex). From: the agent that built it (Claude), 2026-11-25.

## The task

Find performance that 1.10.1 (multi-group sampling and log-sum-exp) and 1.11.0 (fused attention, decode attention,
paged KV cache) left on the table, prove each finding with measurements, and implement the ones that hold up.

- **Priority:** 1.11.0's kernels first, then 1.10.1's sampler.
- **Be adversarial:** don't take my conclusions below as settled, including the alternatives I recorded as losing.
  The measurements are real, but some were taken one change at a time, and a combination may behave differently.
- **Out of scope:** new features (batched multi-sequence decode, training kernels), API redesign, and other modules.

Read `AGENTS.md` first. It holds the build, test and device rules, and the traps already hit. Then read
`docs/primitives.md` (sections `Sampler`, `AttentionF16`, `PagedKvCache`) and `docs/releases/1.10.1.md` and `1.11.0.md`.

## Rules that are not negotiable

- **Accuracy contracts.** Every kernel states a bound or is bit for bit a CPU reference, and the tests check every
  element.
  - **Bounds:** `AttentionF16.fusedContract`, `Reduce.logSumExpContract`.
  - **Bit for bit:** the sampler matches `Sampler.reference`, draw for draw.
  - **A faster form that rounds differently:** for example exp2 with a pre-scaled Q, FP16 accumulators, or a different
    summation order. Either it stays inside the existing bound and its test, or you change the contract, the bound
    in the test, and the docs, with the reason. Never loosen a test to make a kernel pass.
  - **The owner's stance:** precision first. Don't trade accuracy for speed without saying so plainly.
- **Every backend.** A change must pass on native Metal, MoltenVK and lavapipe. Don't ship code that no device here
  can run; Vulkan cooperative matrices, for example, have no hardware to test on.
- **Measurement.**
  - **How:** by GPU time on named hardware (an Apple M4 Max here), after a warm-up, with the best of rounds of at least
    20 ms (the benchmarks already do this). WindowServer adds noise, so repeat a surprising number.
  - **Record:** keep each claim, and the alternatives that lost, in `docs/primitives.md` and the kernel's header
    comment.
  - **Don't add up the stage timings:** per-dispatch timings from `e.profile()` overlap, because the next dispatch's
    timer starts while the last one drains. Measure whole encodes.
- **Kernel builds.**
  - **Check the exit status:** after changing `.slang`, rebuild with
    `PATH=$HOME/VulkanSDK/1.4.341.0/macOS/bin:$PATH sh scripts/build-slang-kernels.sh` and check that it exits 0. A
    `spirv-val` failure stops the build partway and leaves stale kernels; I lost three rounds of measurements to that.
  - **Commit the binaries:** the generated `.spv` and `.metal` files in `src/main/resources/.../kernels/` are
    committed with their sources.
  - **Hand-written MSL** (`src/main/resources/.../metal/*.metal`) is compiled at runtime in safe math mode, with fast
    math off.
- **Git and releases.**
  - **Branching:** work on a branch, for example `perf/1.11-review`, cut from `release/1.11.0`, or from `main` once
    the owner has published 1.11.0. Never commit to `main` or to the release branch.
  - **Publishing:** the owner merges and publishes.
  - **Don't:** run `mvn install` of DynamisGPU between releases (use `-pl ... -am`), deploy to Maven Central, or
    commit real model weights.
  - **Commit messages:** Conventional Commits.

## Commands

From `~/Dynamis/Layer2-Geometry-Animation/DynamisGPU`, with `SDK=$HOME/VulkanSDK/1.4.341.0/macOS`:

```sh
# Metal: attention tests and benchmark (prefill and decode)
mvn -o -pl dynamis-gpu-primitives -am -Pmetal-native,metal-hardware test -Dtest='MetalAttentionTest' \
    -Dgemm.benchmark=true -Dsurefire.failIfNoSpecifiedTests=false
# Metal: sampler, log-sum-exp and the other inference kernels, with the benchmark and per-stage profile
mvn -o -pl dynamis-gpu-primitives -am -Pmetal-native,metal-hardware test -Dtest='MetalInferenceTest' \
    -Dinference.benchmark=true -Dsurefire.failIfNoSpecifiedTests=false
# MoltenVK
VK_DRIVER_FILES=$SDK/share/vulkan/icd.d/MoltenVK_icd.json mvn -o -pl dynamis-gpu-primitives -am -Pvulkan-hardware \
    -Ddynamisgpu.vk.loader=$SDK/lib/libvulkan.1.dylib test -Dtest='VulkanAttentionTest,VulkanInferenceTest' \
    -Dsurefire.failIfNoSpecifiedTests=false
# lavapipe (Linux container)
sh scripts/test-lavapipe.sh -Dtest='VulkanAttentionTest,VulkanInferenceTest' -Dsurefire.failIfNoSpecifiedTests=false
# portable build, including the kernel manifest test
mvn -o -q verify
```

Test output (`worst error/bound`, benchmark lines) goes to stdout. Grep for `^attention`, `^inference` and `^sampler`.

## Where the time goes now (M4 Max, native Metal)

### Fused attention, prefill

32 heads, head dimension 128, causal, FP16 O.

| Sequence | Composed | Fused, matrix path |
|---|---|---|
| 512 | 0.67 ms | 0.42 ms |
| 1024 | 2.22 ms | 1.42 ms |
| 2048 | 8.47 ms | 5.28 ms |

At 2048 the fused path runs at 13 TFLOP/s dense-equivalent, which is about 6.5 TFLOP/s of work actually done, since
the causal mask halves it. The kernel is `metal/attn_flash_simdgroup.metal`:

- **Groups:** 4 SIMD-groups of 8 rows each, key blocks of 32.
- **Staging:** K and V are staged in threadgroup memory with 16-byte copies.
- **Products:** S comes out of `simdgroup_matrix` and is stored to threadgroup memory, then a scalar online softmax
  runs with 4 lanes per row. The accumulators are rescaled by a diagonal-matrix multiply, and P·V is a matrix product.

**Tried, and slower:**

| Variant | 512 / 1024 / 2048 |
|---|---|
| K and V loaded from device memory | 0.85 / 3.0 / 11.4 ms |
| per-half staging copies, with O through a whole-group buffer | 0.61 / 2.21 / 8.64 ms |
| 16 rows per SIMD-group (`ROW_TILES 2`) | 0.98 / 3.2 / 11.4 ms |

**Not tried. These are my best leads:**
1. **Softmax and rescale on the accumulators' elements.** Use `thread_elements()` of `simdgroup_float8x8` instead of
   `simdgroup_store` of S to threadgroup memory and back. Rescale the accumulators per element too, instead of the
   `D/8` diagonal multiplies per block. Check Apple's element-to-lane mapping on hardware before relying on it.
2. **Double-buffer K/V staging** to overlap the next block's copy with this block's products. It needs threadgroup
   memory: about 23 KiB is used of 32, so shrink `sS` first; idea 1 removes it.
3. **Key blocks of 64** (fewer barriers and softmax passes per key). This needs the memory from idea 1.
4. **Mask only the diagonal blocks.** Causal blocks wholly below the diagonal need no per-element masking.
5. **Head dimension 256** has no matrix path; it falls back to the Slang kernel.
6. **exp2 with Q pre-scaled by `scale * log2(e)`**, the common trick. It changes rounding, so see the contract rule.

### Fused attention, Vulkan (MoltenVK, lavapipe)

These run the portable Slang flash kernel (`attn_flash_body.slang`), which is not tuned for Vulkan. On Metal it took
0.66 / 2.5 / 9.9 ms. I never benchmarked it on MoltenVK. Start by measuring it there.

### Decode attention

One query on 32 heads with 8 KV heads, head dimension 128 (`attn_decode_body.slang`).

| Keys | Time | K and V read |
|---|---|---|
| 512 | 40 us | 52 GB/s |
| 4096 | 61 us | 276 GB/s |
| 32768 | 396 us | 340 GB/s |

The M4 Max's bandwidth is around 546 GB/s, so long contexts have headroom. Short contexts look latency-bound: with
the scores and P·V phases removed, a 512-key dispatch still took about 12 us.

**Tried:**

| Change | Result |
|---|---|
| batching 8 V loads before use | helped (740 → 550 us at 32768) |
| 16 loads | no gain |
| `uint4` K loads | no gain |
| one reduction tree for all rows | slower (87 against 57 us at 4096): the group memory cut occupancy |
| shorter key ranges for more groups | no gain, and the combine cost more |
| smaller score buffers (4096 → 2048 → 1024 floats) | each step helped (occupancy) |

**Not tried:**
- **Subgroup reductions** (`WaveActiveMax` and `WaveActiveSum`) in place of group trees. `AGENTS.md` lists which wave
  forms Slang can't emit for Metal. Their order is the hardware's, so the result is bounded, not reproducible, which
  the contract allows.
- **Folding the combine into the decode dispatch:** the last group of a row combines, through an atomic counter.
- **Variants specialised to 4 and 8 rows**, instead of arrays sized 8 with runtime guards.
- **A Metal `simdgroup_matrix` decode** with 4 to 8 rows per KV head padded to 8.
- **Fewer, larger dispatches for short contexts.**

### Combine and per-encode overhead

- **Combine:** `attn_combine` takes about 6 to 12 us at 4 to 128 ranges.
- **Per-encode allocations:** each `AttentionF16` fused encode allocates scratch buffers (partials, and an empty or
  uploaded page table), and so do `Sampler.encode` and `Reduce.logSumExp`. Check whether host-side allocation or
  upload cost shows up in a decode step that encodes many kernels, and whether pooling the scratch helps. Don't
  break the rule that a closed handle stays alive for recorded commands.

### Sampler (1.10.1)

Vocabulary 128256: top-k 40 with top-p takes 76 us, temperature-only 17 us, greedy 12 us.

| Stage | Time |
|---|---|
| sorting runs of 256 | 51 us (10 us without the sort) |
| merge rounds | 16 us |
| final | 14 us |

**Tried, and slower:**
- a radix select in group memory, 67 us for the select alone (contended atomics on the few hot bins);
- full chunk sorts, 68 us;
- sorting 2048 slots per merge, 67 us;
- runs of 64 and 128.

**Not tried:**
- **A prefilter.** The k-th largest chunk maximum bounds the global k-th largest from below, so only elements at or
  above it need sorting. It needs a stage between, or a two-pass stage 1.
- **Subgroup bitonic steps** for strides under the subgroup size, with no group barriers. The subgroup size varies
  across devices: test the smallest that lavapipe gives.

The sampler is bit for bit `Sampler.reference`, and must stay so.

## What to hand back

1. **For each lead, whether pursued or rejected:** what you changed, the before and after numbers from the same
   benchmark, and on which backends it passed.
2. **Commits:** on your branch, one commit per optimization that held up, with docs updated (`docs/primitives.md`,
   the kernel's header comment, and `AGENTS.md` for any new trap).
3. **A short summary at the top of your report:** what is faster, by how much, and what remains.
