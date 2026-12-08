# DynamisGPU

Headless compute for native Metal and Vulkan, plus native Metal and Vulkan geometry upload services for Dynamis Engine. Requires JDK 25.

## Release 2.0.0

The general GPU runtime: compute API, native Metal and Vulkan providers, shader build and general kernels, on Vectrix 5.0.0. Compute only: the graphics connectors are not published in 2.0.0. The ML kernels moved to [DynamisMLKernels](https://github.com/ljramones/DynamisMLKernels). [Release notes](docs/releases/2.0.0.md)

## Release 1.17.1

ShaderBuild can request FP32 preservation of signed zero, infinities, and NaNs in Vulkan kernels. The Vulkan driver checks the device property before creating a pipeline with that execution mode. [Release notes](docs/releases/1.17.1.md)

## Release 1.17.0

DynamisGPU 1.17.0 ships the MeshForge 1.3.0 connector, uses Vectrix 4.1.0, and validates compute replay bounds before submission. Native Metal and Vulkan choose attention staging from each kernel's memory requirement. [Release bundle](https://github.com/ljramones/DynamicGPU/releases/tag/v1.17.0) · [Release notes and installation](docs/releases/1.17.0.md)

CI (`.github/workflows/ci.yml`) runs on every push:
- **Portable build.**
- **Vulkan on lavapipe (fidelity and validation):** the Vulkan compute conformance suite on Mesa's lavapipe.
- **Apple GPU (fidelity and validation):** the native Metal and MoltenVK hardware suites, on a self-hosted macOS arm64 runner (labels `metal`,
  `moltenvk`). This job runs only on pushes, never for pull requests, so code from forks cannot reach that machine.
  It waits in the queue while the runner is offline.

[Graphics pipeline ownership and native Metal/Vulkan parity](docs/adr/0002-graphics-pipeline-ownership.md) describes the boundary between GPU execution, shared math and feature passes.

## Roadmap

[docs/roadmap.md](docs/roadmap.md) lays out the plan, layer by layer:
- runtime (memory pools, command replay, queues);
- the kernel kit;
- the general compute kernels;
- then the flow into Vectrix.

## Modules
- `dynamis-gpu-api`: public GPU contracts (`org.dynamisengine.gpu.api`)
- `dynamis-gpu-vectrix`: GPU data written from Vectrix types (transform layouts and writers, instance
  submission). Meshlet visibility accepts Vectrix frustum planes. See [GPU data layouts](docs/gpu-data-layouts.md), which
  also covers `ShaderLayout` and vertex inputs in `dynamis-gpu-api`
- `dynamis-gpu-kernels` implements general data-parallel algorithms. [Kernel reference](docs/primitives.md)
- `dynamis-gpu-texture` decodes BC7 and generates and quantizes exact LDR mip chains. [Texture connector](docs/texture.md)
- `dynamis-gpu-noise`: FastNoiseLite noise grids on the GPU (`GpuNoise`: plain and domain-warped 2D and 3D fills), from
  fastnoiselitenouveau's Slang port; the only module that depends on fastnoiselitenouveau. See
  [GPU noise](docs/primitives.md#gpu-noise-dynamis-gpu-noise) and the measurements in
  [Noise benchmarks](docs/benchmarks-noise.md)
  `GpuWorldNoise` prepares double-coordinate tiles and volumes with shared terrain edges. [Large-world grids](docs/primitives.md#large-world-terrain-grids)
  `GpuNoise.encode4D` fills a volume at a per-frame fourth coordinate. [Animated 4D slices](docs/primitives.md#animated-4d-slices)
  `GpuNoiseGraph` runs a supported FastNoiseLite `NoiseNode` graph in a single dispatch. [Supported nodes and example](docs/primitives.md#compiled-noise-graphs)
  `GpuGridDerivatives` also computes packed 2D/3D gradients and unit surface normals from existing device buffers. [Sampled-grid derivatives](docs/primitives.md#gradients-and-normals-from-device-buffers)
- `dynamis-gpu-shaders`: the shader build, which compiles Slang kernels to SPIR-V and Metal with every rounding kept
  and records their ABI for `KernelLibrary` (build-time tool)
- `dynamis-gpu-vulkan`: LWJGL/Vulkan graphics and headless compute backend
- `dynamis-gpu-metal`: native Metal backend using JDK 25 FFM and a versioned C bridge
- `dynamis-gpu-test`: mock/testing implementations
- `dynamis-gpu-bench`: ingestion and benchmark runners

## Build And Test
From repo root:

```bash
mvn clean verify
```

Useful module-scoped commands:

```bash
mvn -pl dynamis-gpu-vulkan -am test
mvn -pl dynamis-gpu-bench -am package
```

## Headless Compute

The `api.compute` contracts provide explicit provider/device selection, shared and
private buffers, retained slices, ordered command encoders, compute pipelines,
validated bindings, submissions, and bounded waits. Existing graphics APIs remain
compatible. Neither a swapchain nor a render frame is needed.

```sh
# macOS native Metal build and required hardware tests
mvn -pl dynamis-gpu-metal -am -Pmetal-native,metal-hardware test
# Required Vulkan hardware tests (configure the Vulkan loader/driver if needed)
mvn -pl dynamis-gpu-vulkan -am -Pvulkan-hardware test
# Build locally, then run the same example with either backend
mvn -Pmetal-native install
sh scripts/run-compute.sh example metal 0 131
sh scripts/run-compute.sh example vulkan 0 131
sh scripts/run-compute.sh benchmark metal 262144 100
```

Ordinary builds skip hardware tests explicitly and do not compile Metal sources.
Native applications need `--enable-native-access=ALL-UNNAMED` on the class path.
The example verifies two dependent GPU dispatches with a single final readback.
See the [compute runtime guide](docs/compute-runtime.md) for the shader ABI,
resource lifetimes, native packaging, exact SDK configuration, platform support,
and NeuralNetworks adapter handoff. See the [implementation record](docs/compute-implementation-record.md)
for actual hardware results and remaining validation.

## Runtime Geometry Upload Path

Add `org.dynamisengine:dynamis-gpu-meshforge` to consume MeshForge runtime geometry. The
graphics executor comes from `dynamis-gpu-metal` or `dynamis-gpu-vulkan`. The Phase 11 connector accepts an owned `PackedMesh` or a workspace-borrowed `PackedMeshView`
from MeshForge 2.0.0-alpha.1. Applications using MeshForge 1.3.0 use DynamisGPU 1.17.x.

```java
// executor is the renderer's GpuUploadExecutor. The renderer owns the returned GpuMeshResource.
var payload = runtimeGeometryLoader.load(assetPath).payload();
var plan = org.dynamisengine.gpu.meshforge.PackedMeshUploads.borrowPlan(payload);
var meshResource = executor.upload(plan);
```

`borrowPlan` retains the source bytes. Keep them stable until upload completion.
`toApiPlan(payload)` snapshots the bytes for applications that immediately reuse their packing
workspace. Both accept heap and direct buffers, preserve packed-layout order for shader locations,
and emit each nonempty source draw range in order. The renderer keeps the source material bindings.
With a caller-owned Metal device, create a `MetalGpuUploadExecutor(device)` and reuse it across
uploads. It can retain one released dedicated vertex buffer and one released dedicated index buffer,
up to 64 MiB each by default. Set a smaller per-buffer limit with the two-argument constructor.
Closing the executor releases staging and retired destinations. Each returned graphics buffer binds at
`buffer.offsetBytes()` within `buffer.handle().value()`. Keep its mesh resource open until all
draws using it finish. [MeshForge upload measurements and reproduction](docs/meshforge-upload.md)

`VulkanGpuUploadExecutor` supports three internal modes:
- `SIMPLE`: baseline, per-upload staging/allocation path
- `OPTIMIZED`: Phase 2 path with reusable upload arena, batched copy submit, and initial device-local allocation reuse
- `OPTIMIZED_DEFERRED`: Phase 3 deferred submission + fence-retirement path for sustained throughput scenarios

Phase 5 introduces a minimal upload scheduling boundary in `dynamis-gpu-api`:
- `UploadManager`
- `UploadTicket`
- `UploadTelemetry`
- `DefaultUploadManager` (bounded backlog + pull dispatch with target in-flight control)

### Upload Architecture

DynamisGPU uses a pull-based upload scheduler with a bounded backlog and a target in-flight depth of `2`.

```text
MeshForge
   ↓
GpuGeometryUploadPlan
   ↓
UploadManager
   ↓
TransferScheduler
   ↓
VulkanGpuUploadExecutor
   ↓
GPU
```

This architecture was validated in Phase 4/5 benchmark experiments and is implemented via the UploadManager subsystem.

See:

- `docs/dynamisgpu-phase5-upload-manager-plan.md`

## macOS Vulkan Setup (MoltenVK)
Known-good environment pattern:

```bash
source "$HOME/VulkanSDK/1.4.341.0/setup-env.sh"
export VK_DRIVER_FILES="$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json"
export DYLD_LIBRARY_PATH="$VULKAN_SDK/lib:$DYLD_LIBRARY_PATH"
```

## Run MeshForge Ingestion Harness

```bash
mvn -q -pl dynamis-gpu-bench exec:java \
  -Dexec.mainClass=org.dynamisengine.gpu.bench.ingest.meshforge.MeshForgeVulkanIngestionMain \
  -Dexec.args="--upload-mode=optimized ../MeshForge/fixtures/baseline" \
  -Dexec.classpathScope=runtime
```

Switch mode for comparison:
- `--upload-mode=simple`
- `--upload-mode=optimized`
- `--upload-mode=optimized_deferred`

## Run Sustained Upload Benchmarks (Phase 3)

```bash
mvn -q -pl dynamis-gpu-bench exec:java \
  -Dexec.mainClass=org.dynamisengine.gpu.bench.ingest.meshforge.MeshForgeVulkanSustainedMain \
  -Dexec.args="../MeshForge/fixtures/baseline" \
  -Dexec.classpathScope=runtime
```

Run Phase 4 overlap experiment 4A.1 with configurable in-flight depth:

```bash
mvn -q -pl dynamis-gpu-bench exec:java \
  -Dexec.mainClass=org.dynamisengine.gpu.bench.ingest.meshforge.MeshForgeVulkanSustainedMain \
  -Dexec.args="--phase4-4a1 --max-inflight=2 /Users/larrymitchell/Dynamis/MeshForge/fixtures/baseline" \
  -Dexec.classpathScope=runtime
```

Run Phase 5 manager validation (direct pull vs UploadManager):

```bash
mvn -q -pl dynamis-gpu-bench exec:java \
  -Dexec.mainClass=org.dynamisengine.gpu.bench.ingest.meshforge.MeshForgeVulkanSustainedMain \
  -Dexec.args="--phase5-manager-compare --max-inflight=2 --arrival-pattern=staggered --arrival-jitter-ms=1 /Users/larrymitchell/Dynamis/MeshForge/fixtures/baseline" \
  -Dexec.classpathScope=runtime
```

## Run Vulkan Probe

```bash
mvn -q -pl dynamis-gpu-bench exec:java \
  -Dexec.mainClass=org.dynamisengine.gpu.bench.ingest.meshforge.VulkanProbeMain \
  -Dexec.args="--debug" \
  -Dexec.classpathScope=runtime
```

Minimal SDK-only runtime selection (macOS):

```bash
source "$HOME/VulkanSDK/1.4.341.0/setup-env.sh"
export VK_DRIVER_FILES="$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json"
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
export VK_ADD_LAYER_PATH="$VULKAN_SDK/share/vulkan/explicit_layer.d"
export DYLD_LIBRARY_PATH="$VULKAN_SDK/lib"

mvn -q -pl dynamis-gpu-bench exec:java \
  -Dexec.mainClass=org.dynamisengine.gpu.bench.ingest.meshforge.VulkanProbeMain \
  -Dexec.args="--debug" \
  -Dexec.classpathScope=runtime
```

## Run Vulkan Parity Probe

```bash
mvn -q -pl dynamis-gpu-bench exec:java \
  -Dexec.mainClass=org.dynamisengine.gpu.bench.ingest.meshforge.VulkanParityProbeMain \
  -Dexec.args="--debug" \
  -Dexec.classpathScope=runtime
```

Useful side-by-side checks:

```bash
env | grep '^VK_'
env | grep '^DYLD'
vulkaninfo | head -40
```

## Docs
- [GPU noise benchmarks: GPU against the CPU fills](docs/benchmarks-noise.md)
- [Baseline ingestion note](docs/dynamisgpu-ingestion-baseline.md)
- [Phase 2 upload optimization note](docs/dynamisgpu-phase2-upload-optimization.md)
- [Phase 3 deferred upload note](docs/dynamisgpu-phase3-deferred-upload.md)
- [Phase 3 profiling workflow + decisions](docs/dynamisgpu-phase3-profiling-plan.md)
- [Phase 4 overlap + streaming experiment plan](docs/dynamisgpu-phase4-experiment-plan.md)
- [Phase 4B pull-scheduler plan](docs/dynamisgpu-phase4b-pull-scheduler-plan.md)
- [Phase 5 UploadManager plan](docs/dynamisgpu-phase5-upload-manager-plan.md)
- [LWJGL optimization decision matrix](docs/lwjgl-optimization-decision-matrix.md)
