# Repository guidelines

DynamisGPU is the GPU layer of the Dynamis engine and of its throughput (neural-network) work. It provides:
- a backend-neutral compute runtime (`dynamis-gpu-api`, `compute` packages);
- backends for native Metal and Vulkan (MoltenVK on macOS, any Vulkan driver elsewhere);
- a Slang shader toolchain;
- capability tiers;
- throughput primitives;
- the older Vulkan-shaped graphics helpers (`api.buffer`, `api.gpu`, upload), which are to be consolidated later.

**Start here:**
- **The plan:** [docs/roadmap.md](docs/roadmap.md) lists the milestones in order, each with acceptance criteria
  and where to start.
- **The runtime contract:** [docs/compute-runtime.md](docs/compute-runtime.md) covers the ABI, capability tiers,
  timestamps, kernel errors and the shader toolchain.
- **The primitives:** [docs/primitives.md](docs/primitives.md) covers the kernels, their accuracy contracts and
  measurements.
- For real-checkpoint inference on the M4 Max, start with the fusion, selector and prefill accuracy decisions in
  [the Step 12 hardware report](docs/history/benchmarks-1.15-step12.md).
- For qualified M4 Max GGUF decode routes, replay compatibility and the 4K attention experiment, see [Step 17](docs/history/benchmarks-1.15-step17.md).
- For the K/V routing decision, batched RoPE checks, and matched 4K and 32K continuations, see [Step 18](docs/history/benchmarks-1.15-step18.md).
- For long-context paged decode, the qualified key range, and full-checkpoint results on two 32K prompts, see [Step 19](docs/history/benchmarks-1.15-step19.md).
- For 512-call decode, the qualified exact-attention intervals, and the separate 4K schedule comparison, see [Step 20](docs/history/benchmarks-1.15-step20.md).
- For the M4 Max 4K attention decision and the same-model 32K controls, see [Step 21](docs/history/benchmarks-1.15-step21.md).
- For the matched Step 10–21 scoreboard, long-context selective KV reads, and real four-request shared-prefix experiment on M4 Max, see [Step 22](docs/history/benchmarks-1.15-step22.md).
- For batched private-question ingestion and the LoomFormer, LoopFormer and MoLT research decisions, see [Step 23](docs/history/benchmarks-1.15-step23.md).
- For independently delivered packed requests, the Loom reference adapter, and unrestricted two-hop answers, see [Step 24](docs/history/benchmarks-1.15-step24.md).
- **Releases:** `docs/releases/<version>.md` has the notes for each release.

## Modules

| Module | Package | Holds |
|---|---|---|
| `dynamis-gpu-api` | `org.dynamisengine.gpu.api` | compute contracts (`compute`), SPI (`compute.spi`: `ComputeDevice` validates, `ComputeDriver` is what a backend implements), `KernelLibrary`, layouts (`layout`: `ShaderLayout`, `VertexLayout`), legacy graphics types |
| `dynamis-gpu-vulkan` | `org.dynamisengine.gpu.vulkan` | `compute.VulkanProvider`, `VulkanComputeDriver`, `VulkanFeatures` (tiers, enabled features, SPIR-V capability check); legacy Vulkan helpers |
| `dynamis-gpu-metal` | `org.dynamisengine.gpu.metal` | `MetalProvider`, `MetalDriver`, `MetalNative` (FFM binding), and the Objective-C bridge `src/main/native/dynamis_metal.m` (ABI 3) |
| `dynamis-gpu-shaders` | `org.dynamisengine.gpu.shaders` | `ShaderBuild`: Slang to SPIR-V + Metal with the rounding rules, plus a manifest (build-time tool) |
| `dynamis-gpu-primitives` | `org.dynamisengine.gpu.primitives` | the throughput kernels (`GemmF16`, `AttentionF16`, `Softmax`, `Norms`, the kit primitives, `Logic`, `Cast`, `Gather`, `GradientClip`, ...); list in [docs/primitives.md](docs/primitives.md) |
| `dynamis-gpu-vectrix` | `org.dynamisengine.gpu.vectrix` | GPU data written from Vectrix types (the only module depending on Vectrix) |
| `dynamis-gpu-noise` | `org.dynamisengine.gpu.noise` | `GpuNoise` (FastNoiseLite plain and domain-warped 2D and 3D grids on the GPU) and `GpuNoiseReference` (its CPU twin); the only module depending on fastnoiselitenouveau, as `dynamis-gpu-vectrix` is for Vectrix. See [GPU noise](docs/primitives.md#gpu-noise-dynamis-gpu-noise) |
| `dynamis-gpu-test` | `org.dynamisengine.gpu.test` | the mock backend, and the conformance suites every backend inherits (`ComputeConformance`, `CapabilityTierConformance`) |
| `dynamis-gpu-bench` | | JMH benchmarks of the legacy upload paths |

## Environment

- **JDK and Maven:** JDK 25 and Maven 3.9.
  - **Development machine:** macOS on arm64 with an Apple GPU (an M4 Max so far).
  - **Parent POM:** the external parent `org.dynamisengine:dynamis-parent:1.0.1` comes from Maven Central.
  - **Vectrix:** `dynamis-gpu-vectrix` needs `vectrix-core` and `vectrix-render`, and `dynamis-gpu-primitives` needs
    `vectrix-ml` (version `vectrix.version` in the parent POM), from the
    [Vectrix GitHub release](https://github.com/ljramones/vectrix/releases). Vectrix 4 is not on Maven Central; its
    release is a Maven repository ZIP whose `install.sh` CI runs. `QuantizedMatrix`'s quantization math is Vectrix's
    `BlockQuant`: change it there, not here.
- **FastNoiseLite Nouveau:** `dynamis-gpu-noise` needs `com.cognitivedynamics:fastnoiselitenouveau`
  (`fastnoiselitenouveau.version` in the parent POM, 1.3.0). It is not on Maven Central: install it from its
  [GitHub tag](https://github.com/ljramones/fastnoiselitenouveau) (`mvn -pl noisegen-lib -am -DskipTests install` in a
  checkout of `v1.3.0`), as CI does. The module's `src/main/slang/fastnoiselite.slang` is that release's
  `NoiseShaders.slangSource()`, copied verbatim; `NoiseSlangSourceTest` fails when the two differ.
- **Vulkan SDK:** it lives in `~/VulkanSDK/<version>/macOS` (1.4.341.0 at the time of writing).
  - **What it provides:** the MoltenVK driver, the loader, `spirv-val`, `spirv-dis` and `slangc` 2026.1.
  - **Which slangc:** use the SDK's `slangc`. `/usr/local/bin/slangc` on the development machine is broken, because
    a library is missing. `ShaderBuild` finds slangc through `--slangc`, `$SLANGC`, `$VULKAN_SDK`, `~/VulkanSDK`,
    then `PATH`.
- **Docker:** needed only for the lavapipe harness.
- **Xcode:** full Xcode is not installed, so there is no offline `metallib`. Metal kernels compile at run time from
  MSL source.

## Building and testing

| What | Command |
|---|---|
| Portable build (mock backend; hardware tests skip) | `mvn clean verify` |
| Native Metal hardware suites | `mvn -pl dynamis-gpu-metal,dynamis-gpu-primitives,dynamis-gpu-noise -am -Pmetal-native,metal-hardware test` |
| MoltenVK hardware suites | `SDK=~/VulkanSDK/1.4.341.0/macOS; VK_DRIVER_FILES=$SDK/share/vulkan/icd.d/MoltenVK_icd.json mvn -pl dynamis-gpu-vulkan,dynamis-gpu-primitives,dynamis-gpu-noise -am -Pvulkan-hardware -Ddynamisgpu.vk.loader=$SDK/lib/libvulkan.1.dylib test` |
| GPU noise only (Metal; MoltenVK as above with `VulkanGpuNoiseTest`) | `mvn -pl dynamis-gpu-metal,dynamis-gpu-noise -am -Pmetal-native,metal-hardware -Dtest=MetalGpuNoiseTest -Dsurefire.failIfNoSpecifiedTests=false test` |
| GPU noise benchmark (GPU and CPU baselines; see [docs/benchmarks-noise.md](docs/benchmarks-noise.md)) | add `-Dnoise.benchmark=true` to a noise hardware run, with `-Dtest='MetalGpuNoiseBenchmarkTest'`, `'VulkanGpuNoiseBenchmarkTest'` or `'CpuNoiseBenchmarkTest'`; CSVs land in `dynamis-gpu-noise/target/noise-benchmark` |
| Mesa lavapipe (Linux, CPU Vulkan; what CI runs) | `sh scripts/test-lavapipe.sh` (Docker) |
| One test class | add `-Dtest=ClassName -Dsurefire.failIfNoSpecifiedTests=false` |
| Benchmarks | add `-Dgemm.benchmark=true` (GEMM, attention), `-Dcompute.benchmark=true` (allocation, dispatch overhead, replay) or `-Dkit.benchmark=true` (training and kit kernels: `MetalKitBenchmarkTest`, `VulkanKitBenchmarkTest`) to a hardware run; results print to the test report XML. The full set and its 1.14.1 results: `docs/benchmarks-1.14.1.md` |
| Rebuild the Slang kernels (after editing any `.slang`) | `sh scripts/build-slang-kernels.sh`, then commit the regenerated resources |
| Regenerate the `ShaderLayout` glslang golden | `python3 scripts/gen-shader-layout-golden.py dynamis-gpu-api/src/test/resources/gpu/shader-layout-golden.txt` |

- **Profiles:**
  - **`metal-native`** builds the bridge dylib into `dynamis-gpu-metal/target/classes/native/macos-arm64`.
  - **`metal-hardware`** and **`vulkan-hardware`** set the `compute.metal.required` and `compute.vulkan.required`
    system properties that the hardware test classes are gated on.
- **Reading the output:** test output (capabilities, `worst error/bound`, benchmark rates) goes to stdout, which
  surefire keeps in `target/surefire-reports/TEST-*.xml`.

### CI (`.github/workflows/ci.yml`)

The portable build and both hardware matrices run on every push:
- **Build:** the portable build. It installs Vectrix from its GitHub release first.
- **Vulkan conformance:** lavapipe on Ubuntu.
- **Apple GPU:** native Metal and MoltenVK, on the self-hosted runner `MacBook-Pro-2-metal`.
  - **Labels:** `metal` and `moltenvk`.
  - **Where it runs:** a launchd service in `~/actions-runner/dynamisgpu` on the development machine.
  - **Pushes only:** it never runs for pull requests, so code from forks can't reach the machine.

The Apple GPU and lavapipe matrices each run fidelity and validation jobs. Run every correctness test
in both. Fidelity uses the uninstrumented driver for exact reported allocations, timings and occupancy.
Metal validation enables both shader and API validation. Vulkan validation enables the Khronos layer
and synchronization validation. In validation jobs, assert the reflected kernel declaration exactly and
check the compiled allocation against that declaration and the device limit. Treat a driver validation
error as a build failure.

A new hardware test module must be added to the `-pl` lists of the hardware jobs.

## Writing kernels

- **Language:** Slang. Sources live in a module's `src/main/slang` and are listed in its `kernels.list`, one
  `name source entry [targets]` line each.
  - **Targets:** `targets` is `spirv`, `metal` or both (the default). FP64 kernels are `spirv` only.
  - **Building:** `scripts/build-slang-kernels.sh` builds each module's list into its resources, with a
    `kernels.properties` manifest.
  - **Loading:** `KernelLibrary.load(anchor, dir, manifest, prefix)` loads them and gives bundles, entry points,
    group sizes, buffer slots and the parameter-block layout.
- **ABI:**
  - Declare buffers with `[[vk::binding(i, 0)]]` in slot order, and the `[[vk::push_constant]]` parameter block
    last. Metal buffer indices then equal the slots, and the parameters take the next index, which `ShaderBuild`
    checks.
  - Slang numbers Metal buffers in declaration order, includes too. An include that declares buffers or the
    parameters must come after the buffers before it: the GEMM kernels declare A and B (`gemm_inputs.slang`), then C
    and the epilogue operands (`gemm_common.slang`), then any extra buffers, then the parameters
    (`gemm_epilogue.slang`).
  - Parameter blocks are 32-bit fields. Java writes them little-endian, in declaration order.
- **Variants:** share one body file. Each entry file does `#define OUT_T` / `#define ENTRY` and then
  `#include "x_body.slang"` (see `gemm_body.slang`). Slang `import` is not transitive.
  - **The GEMM family** has one four-line entry file per family, input and output type:
    `gemm_<family>[_bf16|_f32][_h].slang`, defining `IN_KIND` (0 FP16, 1 BF16, 2 FP32), `OUT_T`, `ENTRY` and, for
    the skinny vector build, `VEC`. The tiled family is `gemm_f16`, `gemm_bf16` and `gemm_f32`. `GemmF16.kernel`
    builds the names, and `GemmF16Test` checks that every one exists with the shared ABI.
- **What the build does for rounding:**
  - It compiles at `-O0`, because the optimizer folds `(x + c) - c`.
  - It marks SPIR-V `FAdd`, `FSub` and `Fma` `NoContraction`, but not `FMul`: SPIRV-Cross turns a marked multiply
    into `fma(a, b, 0)`, which loses -0.
  - It prepends the Metal prelude (`fp math_mode(safe)`, `fp contract(off)`).
  - Write `fma` explicitly where you want one.
- **Performance at -O0:**
  - Put `[ForceUnroll]` on every fixed-trip loop. Without it the SPIR-V keeps per-thread arrays in memory, and
    MoltenVK ran a GEMM 14 times slower.
  - Hoist uniform branches out of inner loops. Testing `transB` inside the k loop cost the matrix GEMM about 15 %.
- **Measure host time on per-step paths.** GPU-time benchmarks can't see host recording cost: in 1.11.0's first
  build, re-reading kernel metadata and uploading page tables on every encode cost 3.9 ms for four layers of paged
  decode, against 61 us of GPU time. `AttentionConformance.benchmarkPagedDecode` reports host, GPU and wall time.
- **Benchmark initialized inputs.** Uninitialized buffers can hold NaNs and subnormals, and the decode times first
  published for 1.11.0 were taken on them.
- **Slang drops unused buffers from Metal, not from the reflection.** A kernel variant that never touches a binding
  (the dQ kernel's dV) fails the build's slot check. Declare that binding only in the variant that uses it.
- **Give each thread independent fma chains.** The attention backward computed a thread's two dot products one after
  the other and ran 22 % slower than with them side by side in one loop.
- **Exact optimizers depend on division and sqrt.** `Optimizer` is bit for bit its Java reference only where they are
  correctly rounded (0 ULP measured on all three backends), and because nothing is fused: lavapipe does not fuse fma.
- **System properties reach surefire's JVM as `-Dname=value`, not through `-DargLine`.** An experiment's switch
  passed only through `argLine` was ignored, and its runs timed the unchanged kernels.
- **Force every fallback path in a test.** When all three devices support a fast path (subgroup decode, say), the
  portable path it falls back from never runs on hardware. Give it a package-private switch
  (`AttentionF16.useFixedTreeDecode`) and run its numbers too.
- **Check the kernel build's exit status.** A failed `spirv-val` stops `build-slang-kernels.sh` partway, and the
  kernels after the failing one keep their old binaries: three rounds of 1.11 measurements ran stale kernels. For
  example, a `break` inside a `[ForceUnroll]` loop gave "ID ... does not dominate its use"; use a guard instead.
- **Metal limits on generated code:** a fully unrolled 128-step `fma` chain nests one expression past Metal's 256
  brackets. Unroll an inner block of 8 inside a plain loop.
- **Occupancy follows group memory:** the decode kernel ran 550 us with 16 KiB of scores per group and 396 us with
  4 KiB. One reduction tree for all rows, with 8 times the group memory, was slower than eight trees.
- **simdgroup_matrix kernels:** stage blocks that several SIMD-groups read in threadgroup memory, with 16-byte copies.
  Loading K and V from device memory, one product per load, made fused attention slower than the scalar kernel.
- **Group-wide work on one row** (the 1.10.1 sampler and log-sum-exp):
  - **Spread across groups:** one group per row leaves the GPU idle when there are few rows. Split the row into
    chunks, one group each, and combine the chunks in a second dispatch.
  - **Barriers cost:** a 1024-thread bitonic step costs about 1 us across 126 groups on an M4 Max. Sort only what
    must be sorted (runs, then merges), and size scans and trees to the live slots.
  - **Group-memory atomics on skewed keys contend:** a radix-select histogram of logits puts most keys in a few bins.
    A merge by binary search was faster.
- **Slang traps:**
  - **Groupshared rereads:** Slang's SPIR-V target may reread a local copy of a groupshared value after a barrier.
    Never copy a group variable and then overwrite it; give results their own group variable (`rowMax`, `rowSum`).
  - **Folding:** Slang folds `0.0f + v` even at -O0.
  - **No Metal forms:** Slang has no Metal `WaveActiveAllEqual`, no Metal `double`, and no Metal `CoopMat`.
  - **MSL names:** don't name a variable `half` (an MSL type). SPIRV-Cross keeps the name, and MoltenVK fails pipeline
    creation with `VkResult=-3`, while native Metal (Slang's own MSL) works. 1.14.0's `cast` kernel hit this.
    Cooperative matrices are SPIR-V only, with `using namespace linalg; CoopMat<...>`.
  - **Capabilities:** 16- and 8-bit buffers declare the `UniformAndStorageBuffer16/8BitAccess` capabilities.
  - **Constants:** build infinities from bits, for example `asfloat(0xFF800000u)`, not `1.0 / 0.0`.
  - **Specialization constants:** a `static const` computed from one (`static const bool QK = QFORMAT >= 3`) aborts
    the SPIR-V emitter ("Unhandled global inst"). Use a macro or a function.
- **Publishing partials across groups:** SDK Slang 2026.1 lowers `Atomic<uint>.add(1, MemoryOrder.AcquireRelease)`
  to `memory_order_seq_cst` on an ordinary Metal device atomic. Native Metal rejects this overload. A relaxed
  counter alone cannot publish preceding partial writes across groups. Short decode keeps its whole row in one
  group, and long decode publishes its partials at the dispatch boundary.
- **Hand-written MSL** is for what Slang cannot emit, such as `simdgroup_matrix`. Put it under
  `src/main/resources/.../metal/`, use the same ABI as the Slang kernel, and build a `KernelBundle` with only a
  `METAL` executable (see `GemmF16.simdgroupBundle`).
- **Changing the Metal bridge ABI:** bump `dg_abi()` in `dynamis_metal.m`, `MetalNative.ABI` and the comment in
  `dynamis_metal.h` together. A stale dylib is then refused rather than crashing.

## Device facts that change results

- **Apple GPUs flush FP32 subnormals to zero.** Bounds need a `2^-126` floor; exact tests avoid subnormal results.
- **Metal fuses `a*b + c`** even in safe math mode, unless the source has `#pragma METAL fp contract(off)`. The
  bridge adds that pragma to all runtime-compiled MSL.
- **MoltenVK compiles with fast math unless told otherwise.** `VulkanProvider` turns it off through
  `VK_EXT_layer_settings`.
- **Mesa lavapipe:**
  - It does not fuse `fma` (`GpuCapabilities.FUSED_FMA` is absent).
  - It folds `float(half(s))` back to `s`, so a value rounded to FP16 in registers may not be. Where the rounded
    value matters (the norms' residual stream), round in integer arithmetic (`qF32ToF16` in `quant_common.slang`).
  - It reassociates unmarked arithmetic.
  - Mesa merges `fma(k, a, fma(k, b, c))` unless the `fma` is marked `NoContraction`.
- **Subgroups:** 32 lanes on native Metal, 4 to 32 on MoltenVK, 4 on lavapipe. Kernels must work at any size in
  `[minSubgroupSize, maxSubgroupSize]`.
- **Cooperative matrices:** neither MoltenVK nor lavapipe supports `VK_KHR_cooperative_matrix`. Don't ship a
  cooperative-matrix kernel until there is hardware to run it.
- **Tiers measured on each target:** see the table in `docs/compute-runtime.md`.

## Runtime traps

- **LWJGL's `MemoryStack` is 64 KiB per thread.** Allocate per-command structures in a frame per command
  (`try (var local = MemoryStack.stackPush())`), never in the frame that spans a whole command list: the Vulkan
  backend failed past about 1,170 dispatches per submission until 1.8.0 (`ComputeConformance.runsLongCommandLists`).
  The error is LWJGL's `OutOfMemoryError("Out of stack space.")`, which kills the surefire fork.
- **Don't index a vector by a runtime component** (`v[w & 3]` on a `uint4`) in a hot loop: the compiler spills the
  vector to memory. The first quantized decode kernel ran at 52 GB/s for that reason; read scalar words instead.
- **Size register arrays to what the dispatch needs.** A kernel that keeps 16 rows of accumulators for a one-row
  decode runs with few threads in flight. Bound the arrays with a specialization constant (`QROWS` in
  `gemm_q_skinny_body.slang`), and the driver drops the dead ones.
- **Measuring bandwidth:** warm the GPU up first (its clocks ramp up under load; the first shape measured ran 1.7
  times slow). Rotate through copies of the data larger than the system cache (256 MiB on an M4 Max is enough), or a
  repeated matrix is served from the cache, faster than memory.
  - **Benchmark inputs:** pooled buffers have undefined contents. Initialize Q, K, V and logits before timing.
    For a data-dependent filter, measure both tied and varied logits.
  - **GPU timing:** overlapping per-dispatch timestamps cannot be summed into encode latency. Time the submission.
    GPU clocks can speed up after calibration. Check the duration of each measured round and repeat short rounds.
  - **Round length:** size each timed round to about 20 ms of GPU work, after an untimed round. Rounds of 1 ms after
    host-side setup ran up to twice slow, and a busy desktop (WindowServer composites on the GPU) makes them noisier.
- **Read per-tile parameters with the tiles.** A load issued after a step's last barrier, and used at once, leaves
  every thread waiting on it: staging the quantized kernel's scales with the tiles took Q4K prefill from 64 ms to
  4.0.
- **Neighbouring lanes, different branches:** a branch that depends on the lane's data (the K scales' `j < 4`)
  diverges within a SIMD group. Compute both sides and select.
- **Writable bindings may not overlap another binding** ("Writable dispatch bindings overlap"). For an in-place
  update, bind the buffer once and read through the writable slot (`inPlace` in the norm and RoPE kernels), and give
  an unused writable slot its own scratch buffer rather than the shared read placeholder.
- **Near zero, compare absolutely:** the ULP distance from a tiny value to 0 counts every float in between (about
  850 million from 1.5e-8), so a bound with an absolute term must be checked as an absolute difference.
- **Benchmarks record many dispatches per submission.** Long command lists are a good stress test; keep
  `-Dgemm.shapes=true` and `-Dgemm.benchmark=true` running on MoltenVK as well as Metal.

## Testing conventions

- **Backend suites:**
  - `ComputeConformance` and `CapabilityTierConformance` (dynamis-gpu-test) are abstract JUnit classes.
    `MetalComputeTest`, `VulkanComputeTest` and `MockComputeTest` extend them, so every backend runs the same
    contract.
  - Primitives follow the same pattern: an abstract `XConformance` plus `MetalXTest` and `VulkanXTest`, gated with
    `@EnabledIfSystemProperty(named = "compute.metal.required" / "compute.vulkan.required", matches = "true")`.
- **Accuracy contracts:** every kernel has one, and the tests check every output element against it.
  - **Bit for bit with a CPU reference:** for example `GemmF16.reference`. Comparing the whole buffer also proves
    that padding and gaps were not written.
  - **Or a stated bound,** computed in double precision from the same inputs.
  - **Report:** print the worst `error / bound`.
- **Capabilities:**
  - A reported capability must be exercised, by a tier kernel with exact checks.
  - An unreported one must be refused: pipeline creation fails with `ComputeException.Code.UNSUPPORTED`.
- **Benchmarks:**
  - They are opt-in (`-Dgemm.benchmark=true`).
  - They measure GPU time (`GpuSubmission.gpuTime()`) over back-to-back dispatches in one submission, and print wall
    time too.
  - Record measured numbers in the docs, with the alternatives that lost.
- **Transfers:** uploads and downloads move whole 32-bit words, so pad FP16 arrays to an even length.

## Repository rules

- **Branches:** do work on a branch and push branches. The maintainer merges to `main` and publishes releases;
  agents do not push `main`.
- **Commits:** Conventional Commits (`feat(scope):`, `fix:`, `docs:`, `ci:`, `chore: release X`), in the imperative.
- **Don't run `mvn install` between releases.** The project version stays at the last release until the release
  commit, so installing overwrites the released artifacts in `~/.m2`. Releases are on GitHub, so a mistake can be
  repaired from the release zip.
- **Testing a consumer** (vectrix-gpu) against unreleased DynamisGPU: copy `~/.m2/repository` to a scratch
  directory, `mvn -Dmaven.repo.local=<copy> install -DskipTests` there, and test the consumer with the same
  `-Dmaven.repo.local`.
- **Maven Central is not used:** distribution is GitHub releases plus local installation. Don't run any deploy or
  Central profile (`-Prelease`).
- **Untestable code:** don't ship code that no available device can run.

## Releasing

1. **Branch** `release/X.Y.Z` from the finished work.
2. **Bump the version:**
   - the root POM `<version>` and `<scm><tag>`;
   - the parent version in every module POM. `dynamis-gpu-meshforge`'s `meshforge-runtime` dependency is external,
     so leave it alone.
   - the README "Release" section.
3. **Finish `docs/releases/X.Y.Z.md`** in the shape of the previous release. It needs:
   - New;
   - Behaviour changes to check;
   - Install and consume (every artifact);
   - Verification, with measured test counts per target.
4. **Verify:**
   - the portable build;
   - the Metal and MoltenVK hardware suites;
   - `scripts/test-lavapipe.sh`;
   - vectrix-gpu against the new version (`mvn -Pmetal,vulkan -Ddynamisgpu.version=X.Y.Z test` in
     `vectrix/vectrix-gpu`, with the MoltenVK environment), once the packaging step has installed it.
5. **Commit** `chore: release X.Y.Z`, then package. Run
   `VK_DRIVER_FILES=... sh scripts/package-release.sh -q -Ddynamisgpu.vk.loader=...`.
   - **Hardware suites:** it re-runs both and deploys to `target/release/repository`.
   - **Outputs:** `dynamisgpu-X.Y.Z-maven.zip`, `SHA256SUMS` and the jars.
   - **Local install:** it also installs X.Y.Z locally, which is correct for a new version.
6. **Push the branch** and wait for CI to pass.
7. **The maintainer publishes:**

   ```sh
   git switch main && git merge --ff-only release/X.Y.Z && git push origin main
   git tag vX.Y.Z && git push origin vX.Y.Z
   cd target/release && gh release create vX.Y.Z --title "DynamisGPU X.Y.Z" \
     --notes-file ../../docs/releases/X.Y.Z.md dynamisgpu-X.Y.Z-maven.zip SHA256SUMS *.jar
   ```

**Coupling with Vectrix** (`Layer1-Foundation/vectrix` in the Dynamis monorepo):
- **vectrix-gpu → DynamisGPU:** vectrix-gpu pins `dynamisgpu.version`, and Vectrix CI downloads that DynamisGPU
  bundle from its GitHub release. So a DynamisGPU release must be published before Vectrix can move to it.
- **DynamisGPU → Vectrix:** `dynamis-gpu-vectrix` pins `vectrix.version`.
- **Shared shader build:** vectrix-gpu builds its kernels with this repository's `ShaderBuild`
  (`vectrix-gpu/scripts/build-kernels.sh`).
- **Who does what:**
  - vectrix-gpu holds the exact (bit-for-bit) twins of Vectrix's CPU kernels.
  - DynamisGPU holds the throughput primitives and all reusable GPU plumbing.

## State at the time of writing (2026-11-25)

- **Published:** 1.0.x to 1.11.1 are on GitHub; 1.12.0 is prepared on `release/1.12.0`.
  - **1.5.0:** memory pools, blocking waits, recordings, the memory budget, per-dispatch timing and the Vulkan
    pipeline cache.
  - **1.6.0:** queues and synchronization, indirect dispatch, arenas and interop.
  - **1.7.0:** the kernel kit, and the `Elementwise`, `Reduce`, `Scan` and `NanCheck` primitives.
- **1.8.0:** the GEMM family.
- **1.9.0:** quantized weights.
- **1.9.1:** K formats, block 128 and GGUF import. `scripts/ggml-oracle.py` (with gguf-py) writes the GGML test
  samples.
- **1.10.0:** inference kernels (norms, RoPE, embedding, sampling, activations, log-sum-exp).
- **1.10.1:** fast sampling and log-sum-exp.
- **1.11.0:** attention at scale (flash, decode, paged KV cache), with an independent optimization review.
- **1.11.1:** batched decode.
- **1.12.0:** training kernels.
- **1.12.1 (matrix attention backward):** built on branch `feat/matrix-backward`; see `docs/releases/1.12.1.md`.
- **1.13.0:** QuantizedMatrix on Vectrix 4.0's BlockQuant (published 2026-11-25).
- **1.14.0 (NNJava's tensor programs):** `Logic`, `Cast`, `Gather`, `GradientClip`, reductions along any axis, sigmoid
  and tanh, RoPE backward, Softmax valid-length masks. See `docs/releases/1.14.0.md`.
- **1.14.1:** fused valid-key-length masking for inference and training. Use the same GPU uint32 length buffer
  and positive query-head group size for forward and backward. Empty rows have zero output, negative-infinity LSE
  and zero gradient contributions. The NNJava adapter example and raw shader binding changes are in
  [the release notes](docs/releases/1.14.1.md). The independent [KV study](docs/paged-kv-study.md) retains FP16 cache pages.
- **Next:** convolution/pooling and mixed-precision training follow NNJava's priorities in `docs/roadmap.md`.
- **Incremental kernel builds:** `build-slang-kernels.sh` rebuilds every kernel (about 90 s). While iterating, building
  a subset into a scratch directory and merging its lines into `kernels.properties` works, but run the full script
  before committing: it also refreshes `source.sha256`, which `ShaderBuildTest.sourceHashMatchesTheManifest` checks.

## Archived benchmark evidence

The 1.15 step reports live in [benchmark history](docs/history/). To run commands that read `docs/evidence/`, verify the ZIP against `SHA256SUMS` and extract it at the repository root. [Evidence release](https://github.com/ljramones/DynamicGPU/releases/tag/evidence-1.15)
