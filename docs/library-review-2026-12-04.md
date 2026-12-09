# DynamisGPU library review (2026-12-04)

A whole-library review: the good, the bad, the ugly, and what is missing.

- **Reviewed:** `perf/1.15` at `0a507f3`. Line numbers refer to that commit.
- **Compared against:** `main` at `ff6f38c` (1.16.0, 41 commits ahead, adding `dynamis-gpu-noise`, `dynamis-gpu-meshforge`,
  images and samplers). Every serious bug below was checked there and is still present, sometimes at shifted lines.
- **Method:** four passes:
  - the compute API, validation layer and Metal backend, plus CI and repository hygiene;
  - the Vulkan backend, both the compute driver and the legacy graphics and upload helpers;
  - the Java side of the primitives;
  - the Slang kernels, hand-written MSL and the shader toolchain.
- **Verification:**
  - **Re-verified:** the item was re-read in the code on both branches.
  - **Traced:** the finding comes from a review pass that followed it through the code, but it was not independently
    re-read.
  - No files were changed while reviewing.

## Bottom line

The compute core is unusually disciplined: one validation layer for every backend, real accuracy contracts, and a shader
toolchain that controls rounding. The bugs sit in places that no available test device runs: the dedicated transfer
queue, ray tracing, the legacy upload path and recording replay. The library has also been tuned around one machine (an
M4 Max) and one model (Llama-3-8B). And the repository carries a lot of weight that is not the library.

## Good

- **One validation layer for every backend.**
  [`ComputeDevice`](../dynamis-gpu-api/src/main/java/org/dynamisengine/gpu/api/compute/spi/ComputeDevice.java)
  validates in one place for Metal, Vulkan and the mock:
  - byte ranges, alignment and buffer usage;
  - overlapping writable bindings, and a dispatch that writes its own indirect arguments.

  Resources are reference-counted, so a handle can be closed while the GPU still uses it. Kernels can report
  data-dependent errors (`KernelErrors`) without killing the device.
- **The accuracy contracts are real.**
  - **References:** the CPU references reproduce the kernels' summation order, down to the skinny GEMM's lanes and tree
    (`GemmF16.java:784-801`, `QuantizedGemm.java:345-381`).
  - **Checks:** the conformance suites check every output element against a bound computed in double precision.
  - **Unused data:** unused K/V entries are filled with NaN to prove they are never read.
  - **Fallbacks:** the fallback paths are forced to run (`useFixedTreeDecode`, `useScalarBackward`).
- **Rounding is controlled in the toolchain.**
  - **SPIR-V:** `NoContraction` is set on FAdd, FSub and Fma but not on FMul, which keeps -0 under SPIRV-Cross.
  - **FP16 rounding:** it is done in integer arithmetic (`quant_common.slang`), which defeats lavapipe's `float(half(x))`
    folding.
  - **FMA:** fused FMA is measured on the device (`FeatureProbe`), not assumed.
- **The kernel interface is enforced at build time and load time.**
  - **Parameter blocks:** `ParameterLayout.Block` writes them by field name and checks each field against the reflected
    manifest.
  - **32-bit fields:** they go through `Checks.u32`.
  - **Buffer slots:** they must be contiguous, and the Metal buffer indices must equal them.
  - **Committed binaries:** all 271 committed artifact hashes and the 3 `source.sha256` files were recomputed and match,
    so the committed kernels are current.
- **Deterministic where it matters.**
  - Scatter-add uses no float atomics.
  - The attention backward runs in a fixed order.
  - The sampler's random numbers come from a counter.
  - Gather and embedding check their indices on the GPU.
- **The kernels themselves are sound.** The kernel pass found no groupshared race and no barrier divergence in flash and
  decode attention, the combine, the backward pass, softmax, log-sum-exp, the norms, RoPE, the sampler or the GEMM family.
  - **Masked rows:** rows that are entirely `-inf` give `m = -inf`, `l = 0` and an output of 0 everywhere.
  - **Subgroups:** kernels do not depend on subgroup width, and `sample_shuffle.slang` checks the lane-to-thread mapping
    at run time and falls back to group memory.
- **CI runs three backends.**
  - **Backends:** lavapipe, native Metal and MoltenVK.
  - **Cross-backend:** a Metal-against-MoltenVK harness compares the two.
  - **Safety:** the self-hosted Mac runner runs on pushes only, so pull requests from forks never reach it.
- **The Metal bridge is small and versioned.** It refuses a stale dylib through an ABI check. Waits block on a
  completion handler and a semaphore instead of polling.
- **The Vulkan driver.**
  - **Stack discipline:** it takes one LWJGL stack frame per command.
  - **Pipeline cache:** it persists, keyed by device and driver UUIDs, written atomically.
  - **Features:** it enables exactly the features it reports.
  - **SPIR-V:** malformed modules are rejected before the driver sees them.
- **`AGENTS.md`** is a genuinely valuable record of measured device traps.

## Bad (ranked)

1. **High: silent wrong results from buffer-identity confusion.** *Re-verified.*
   - **Code:** `Norms.same` (`dynamis-gpu-primitives/.../Norms.java:210-213`).
   - **The bug:** it treats two buffers as the same storage when offset and size match and `descriptor()` returns the
     same object. Every buffer from `ComputeDevice` is a `BufferSlice` that keeps the caller's descriptor object
     (`ComputeDevice.java:64,236`). So two `device.allocate(d)` calls with one shared `d` compare as the same buffer.
   - **The effect:** the in-place path then binds a placeholder in place of the input, and the kernel reads the output
     buffer as its input, with no error. This affects:
     - Norms with a residual (`Norms.java:111,118`);
     - `Rope` (`Rope.java:147`);
     - `CrossEntropy` (`CrossEntropy.java:68`): wrong loss and gradient.
   - **Why tests miss it:** the test helpers build a new descriptor for every buffer
     (`GemmF16Conformance.java:71-73`).
   - **Root cause:** the API cannot say whether two buffers share storage.
2. **High: the dedicated transfer queue issues invalid Vulkan.** *Re-verified.*
   - **Code:** `dynamis-gpu-vulkan/.../compute/VulkanComputeDriver.java` (`:444` and `:343` on `main`).
   - **The bug:**
     - `vkCmdResetQueryPool` is recorded on a transfer-only queue whenever that family has timestamp bits (`:418`).
       The command is valid only on graphics and compute queues (plus video and optical-flow queues).
     - The barrier on that queue uses only the transfer stage but keeps `SHADER_WRITE` and `SHADER_READ` access masks
       (`:311-319`).
   - **The effect:** every discrete NVIDIA or AMD GPU with a DMA queue hits this.
   - **Why it was not seen:** the comment at `:65-67` says no test device has such a queue, which breaks the
     repository's own rule against shipping code no available device can run.
3. **High: building a TLAS or BLAS overflows the LWJGL `MemoryStack`.** *Re-verified.*
   - **The bug:** `VulkanRayTracingTlasCapability.java:157-158,344-372` allocates 64 bytes of instance data plus an
     address and a transform per instance, all in one stack frame.
   - **The effect:** it fails with "Out of stack space" at about 480 instances, the trap `AGENTS.md` documents.
     `VulkanRayTracingBlasCapability.java:312,341` fails the same way at about 330 regions.
4. **Medium-high: the legacy upload executor frees memory the GPU may still use.** *Traced.*
   - **Fence timeout:** `VulkanGpuUploadExecutor.java:290-311` destroys the fence, frees the command buffer and resets
     staging in `finally`, even when the 5 s fence wait timed out. The next batch can overwrite staging the GPU is still
     reading. `close()` (`:262-283`) behaves the same way.
   - **Executor close:** it destroys pooled buffers that returned `GpuMeshResource`s still lease
     (`VulkanDeviceLocalBufferPool.java:70-84`).
   - **Release:** `Lease.release` changes the free list without the executor's lock, and returns the buffer at once,
     with no GPU retirement.
5. **Medium: replaying a recording bypasses the host-side bounds checks, and nothing guards on the device.**
   *Re-verified.*
   - **What replay checks:** `GpuRecording.parameters`, `groups` and `bind` check only byte counts, device limits and a
     4-byte minimum per slot (`ComputeDevice.java:620-650`, `KernelLibrary.java:247`).
   - **No robustness:** Vulkan does not enable `robustBufferAccess`.
   - **Concrete case:**
     - `gemm_q4k_fused_up_gate.slang:30-38` has no group guard, while its sibling `gemm_q_packed_single.slang:115-116`
       added one "because a replay can request more groups".
     - A replay with more groups reads and writes out of bounds.
     - Specialization tiers also clamp replayed parameters silently (`attn_decode_body.slang:72`,
       `gemm_q_skinny_body.slang:28`).
6. **Medium: fused decode throws above 131,072 keys for grouped-query shapes.** *Re-verified.*
   - **The bug:** `AttentionF16.split` (`AttentionF16.java:225-234`) caps each key range at `1024 / rows` keys and the
     combine at 1024 ranges.
   - **Failing shapes:** 64 query and 8 key/value heads (Llama-3-70B at 128K), 32 and 8 heads with 2 queries, and 28
     and 4 heads.
   - **The contradiction:** `fusedSupports` (`:207-210`) reports these shapes as supported. Batched decode has no such
     cap.
7. **Medium: `PagedKvCache.write` does not enforce copy-on-write.** *Traced.*
   - **The bug:** it checks only `position + tokens <= s.tokens` (`PagedKvCache.java:243`).
   - **The effect:** after `fork`, or a `truncate` back into a shared prefix, a write overwrites the sibling sequence's
     cache. This breaks the invariant documented at `:27-28`.
8. **Medium: reproducible mode does not cover fused attention.** *Traced.*
   - **The promise:** `docs/primitives.md:1161-1163` promises the same bits on every device.
   - **The gap:**
     - `matrixPath`, short decode and subgroup decode ignore `KitOptions` (`AttentionF16.java:251-320`); only the
       backward pass checks it (`:654`).
     - Primitives read the mode at different times: at create in GEMM and attention, at each encode in quantized GEMM
       and the attention backward.
9. **Medium: Softmax treats NaN differently per device.** *Re-verified.*
   - **The cause:** `softmax_body.slang:49,66` uses hardware `max`, which is `FMax` in SPIR-V; which operand it returns
     for a NaN is undefined, and Metal's `fmax` drops it. Then `inv = sum > 0 ? 1 / sum : 0` (`:81`) turns a NaN sum
     into zeros.
   - **The effect:** one NaN score gives a mostly-zero row on one device and an all-NaN row on another.
   - **Elsewhere:** the log-sum-exp kernel propagates NaN by contract through `dg_max`.
10. **Medium: two Metal problems.** *Re-verified.*
    - **Fill:** in `MetalDriver.submitBatch` it allocates a staging buffer as big as the fill, and writes every word in
      a Java loop. Zeroing 1 GiB costs 1 GiB of staging. Metal's `fillBuffer` covers byte patterns, zero included,
      for free.
    - **macOS 13 and 14:** there the bridge compiles MSL with `fastMathEnabled = NO` but without
      `#pragma METAL fp contract(off)` (`dynamis_metal.m:117-121`). Metal then fuses `a*b + c`, which breaks the exact
      contracts. The bridge is still built for, and documented as supporting, macOS 13+, which no available machine can
      test. *Resolved 2026-12-09: macOS 15 is the minimum; the fallback is removed and loading refuses earlier macOS.*
11. **Low: Metal leaks.** *Re-verified.*
    - **Fence waits:** `ComputeDevice.Fence.await` waits in 10 ms slices (`ComputeDevice.java:172`), and each slice
      registers a new `MTLSharedEvent` listener block (`dynamis_metal.m:82`). A long or unsignalled wait accumulates
      them.
    - **Batches:** in `MetalDriver.submitBatch`, the `dg_batch_wait_event` calls run before the `try`, so a failure
      there leaks the batch.
12. **Low: a failed feature probe poisons the device permanently.** *Re-verified.*
    - **The bug:** `FeatureProbe.measure` catches the failure and logs "reporting no fused fma", but
      `Submission.poll` has already stored it as the device's permanent `queueFailure` (`ComputeDevice.java:540`).
    - **The effect:** the caller's first submission fails with the probe's exception.
13. **Low: Vulkan capability gating.** *Traced.*
    - **Unknown capabilities:** `VulkanFeatures.checkModule` passes any SPIR-V capability that is not in `gated()`
      (`VulkanFeatures.java:150`), for example `VulkanMemoryModel` or `CooperativeMatrixKHR`. That contradicts the rule
      that unreported capabilities are refused.
    - **Bindless limits:** `VulkanBindlessHeapFactory.java:83-92,136-155` checks the plain descriptor limits instead
      of the update-after-bind limits the layout actually needs. It also sets `UPDATE_AFTER_BIND` on uniform buffers
      without checking that feature.
14. **Low: smaller legacy Vulkan issues.** *Traced.*
    - **Double free:** `vkFreeCommandBuffers` runs twice on BLAS and TLAS error paths.
    - **Bindless generations:** the generation counter wraps after 2^24 reuses, leaving that slot permanently stale.
    - **Error-path leaks:** `VulkanBufferOps`, the BLAS storage, the bindless factory and `VulkanImageOps` leak
      resources when an operation fails partway.
    - **Interop barriers:** `recordInto` places barriers for compute and transfer stages only, and the `GpuInterop`
      Javadoc does not tell callers to add their own graphics-stage barriers.

## Ugly

- **Shipping code is tuned to one machine and one model.**
  - **Device checks:** the adapter name `"Apple M4 Max"` plus a 40-core count (`QuantizedGemm.java:76-83,308`,
    `GemmF16.java:429`, `AttentionF16.java:124-128`).
  - **Model shapes:** Llama-3-8B shapes are compile-time constants in kernels (`gemm_q_packed_single.slang:25-28`,
    `gemm_q4k_fused_up_gate.slang:10-11`). A decode completeness check is hard-coded to 32/8 heads, head dimension
    128 and 64-token pages (`attn_decode_body.slang:289-291`).
  - **Lookup tables:** key windows for long decode (`AttentionF16.java:446-453`), and Q6K width cutoffs
    (`QuantizedGemm.java:179-201`).
  - **Cost model:** `GemmF16.Costs` applies fitted constants (5.5 TFLOP/s, 400 GB/s) to every vendor.
  - **Effect:** an M4 Pro, an M5, a 32-core part or a renamed adapter silently takes different routes. Five SPIR-V
    modules that hard-code 32 lanes ship although they can never be selected.
- **There are two unrelated Vulkan stacks.**
  - **The compute runtime:** it uses the driver SPI, pooled 64 MiB blocks and `ComputeException`, on the owner thread.
  - **The legacy half:** it takes raw `VkDevice` and `VkQueue` handles, uses `GpuException`, and gives every buffer
    its own memory. It drains the graphics queue with `vkQueueWaitIdle` everywhere; one texture upload costs three
    drains.
  - **Duplication:** buffer creation, memory-type selection and four one-shot submit helpers exist in both halves.
  - **Stubs:** `VulkanComputeCullingDispatch.dispatch` and `VulkanFrameUniformCoordinator.flush` are public no-ops.
    The meshlet "capabilities" compute on the CPU. `OPTIMIZED_DEFERRED` behaves exactly like `OPTIMIZED`.
  - **Dead duplicates:** several classes are older copies of LightEngine's own versions (`buffer/*`,
    `VulkanSkinnedMeshUniforms`, `VulkanMorphWeightUniforms`, `VulkanDescriptorResources`). Swapchain and frame
    synchronization code sits in a headless compute module.
  - **The API module:** meant to be backend-neutral, it ships `api.gpu.VkCommandBuffer`, ray-tracing and meshlet types,
    and a second `GpuBuffer` interface (`api.buffer` beside `api.compute`).
  - **Type leaks:** public Vulkan signatures take LWJGL types, yet `module-info` does not require `org.lwjgl.vulkan`
    transitively.
- **Generated code dwarfs its source.**
  - **Volume:** 5.4K lines of Slang become about 186K lines of committed MSL, only 15% of it distinct. 286 committed
    `.spv` and `.metal` files total about 14 MB. `gemm_q_tiled.metal` and `gemm_q_tiled_h.metal` differ in 42 of
    6,542 lines.
  - **Why:** `-O0` plus `[ForceUnroll]` over 16 accumulators, with one entry file per type permutation.
  - **Rebuild cost:** a full kernel rebuild takes about 90 s, and `AGENTS.md` documents hand-merging manifest lines to
    work around it.
- **The repository is mostly evidence.**
  - **Size:** `docs/` is 100 MB and holds 3,186 of the 4,109 tracked files: 988 JSON, 955 CSV, 336 Python, 75 Java, a
    zip.
  - **Contents:** it includes copies of library sources (`AttentionF16.java`, `dynamis_metal.m`), and ML architecture
    research (the Loom work) that belongs with NNJava.
- **Hygiene.**
  - **`build.sh`:** it runs `mvn clean install`, which `AGENTS.md` forbids between releases.
  - **`deploy.sh`:** it runs `mvn -Prelease deploy` to Sonatype, although the rules say Maven Central is not used and
    forbid that profile.
  - **Static analysis:** no Checkstyle or SpotBugs is configured in this repository or its parent, despite the
    monorepo `CLAUDE.md`.
  - **Style:** the compute core packs several statements onto each line, which makes the code and its diffs hard to
    read.
  - **Stale docs:**
    - `AGENTS.md` says bridge ABI 3; the code is at 6, and 7 on `main`.
    - Its "State at the time of writing" says 1.12.0 is prepared, while listing 1.14.1 further down.
- **The public API leaks backend plumbing.** `GpuReadback` is a public class whose public `complete` and `fail`
  methods let any caller forge a result. All buffer declarations except about ten are `RWStructuredBuffer`, inputs
  included, so read/write access is hand-maintained in Java instead of reflected.
- **Tests and experiments are mixed.**
  - **Experiments:** about 2.3K lines of probes and benchmarks (`PerfProbeConformance`, `SelectorBoundaryProbe`,
    `HostDecodeProbe` and others) live in `src/test`; they belong in `dynamis-gpu-bench`.
  - **False passes:** tests that `return` early when a feature is missing count as passed instead of skipped.
  - **Unasserted padding:** for algorithms that are not bit-exact, untouched padding is printed, not asserted.
  - **No numerics in the portable build:** the mock cannot run kernels, so `mvn verify` checks no primitive numerics.

## Missing

- **Validation layers in CI.** `VK_LAYER_KHRONOS_validation` with synchronization validation on lavapipe and MoltenVK,
  and `MTL_SHADER_VALIDATION` on Metal. Bug 2 would have been caught on day one.
- **A test that compiles every kernel on Metal.** None of the 121 generated MSL kernels is compiled until its first use,
  and Linux CI compiles no MSL. There is no offline metallib, and no `MTLBinaryArchive`; the cost of compiling the
  6-7K-line generated sources was never measured.
- **Concurrency.**
  - **Threads:** devices are confined to their creating thread, so encoding cannot be spread across threads.
  - **Dispatch:** Metal runs every dispatch serially, and Vulkan puts a global barrier before every command. Bindings
    already declare read or write access, which is enough to place barriers only on real hazards.
  - **Metal recordings:** they re-encode every run (`prepare` returns `Unprepared`); indirect command buffers would
    avoid it.
- **The data path.**
  - **Uploads:** they take only `byte[]`, and the encoder clones it again.
  - **Downloads:** they copy twice.
  - **No direct transfer for private buffers:** there is no `MemorySegment` path into private buffers.
  - **Size limits:** host transfers are capped at 2 GiB. Vulkan reports `maxBufferBytes` as `maxStorageBufferRange`,
    which keeps every buffer under 4 GiB.
  - **Readback memory:** downloads do not prefer `HOST_CACHED` memory.
- **Recovery and shutdown.**
  - **Failure is permanent:** `queueFailure` is never cleared.
  - **Fixed timeouts:** 30 s waits are hard-coded in `Submission.close`, `Recording.idle` and device close.
  - **Vulkan shutdown:** there is no `vkDeviceWaitIdle` before close and no `VK_EXT_device_fault` diagnostics.
  - **Adapter identity:** Vulkan adapters are matched by index, not by device UUID.
- **Library basics.**
  - a tensor or dtype type;
  - a buffer storage-identity or overlap query (the fix for bug 1);
  - FP16 and BF16 elementwise ops and reductions;
  - per-device profiles or autotuning instead of name checks;
  - caller-supplied workspaces;
  - shape fuzzing for tails, strides and page boundaries.
- **Ops that NNJava will need beyond the roadmap's convolution and pooling.**
  - permute, transpose and concat copies;
  - sliding-window and ALiBi attention;
  - a quantized KV cache;
  - FP8 and INT8 activation GEMM;
  - MoE routing;
  - a fused QKV, RoPE and KV write;
  - dropout;
  - mixed-precision loss scaling.
- **Kernel staleness checks on pull requests.**
  - **Today:** the rebuild test `assumeTrue`-skips without `slangc`, so it runs only on the push-only Mac runner. The
    portable source hash covers only top-level `.slang` files, not includes, `kernels.list` or `ShaderBuild` itself.
  - **The fix:** a pinned, downloadable `slangc` would let the rebuild run on Linux pull requests.
  - **Load time:** `KernelLibrary` should verify the artifact hashes it already records.

## What to do first

1. Add a storage-identity query to the buffer API and fix bug 1.
2. Turn on Vulkan validation with sync validation in the lavapipe and MoltenVK jobs, then fix the transfer-queue path
   (bug 2).
3. Validate replayed parameters and group counts against the kernel's real bounds, or add device-side guards (bug 5).
4. Replace adapter-name gates with a device profile keyed on measured capabilities.
5. Move the legacy Vulkan half and `docs/evidence` out of this repository.
