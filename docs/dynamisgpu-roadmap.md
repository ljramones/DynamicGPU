# DynamisGPU roadmap: the engine's GPU execution layer

Status: Approved direction, 2026-12-04. It starts once the restructure work order (in MeshForge's `docs/`,
with its Amendment 1) is complete.

## What DynamisGPU is

DynamisGPU is the engine's GPU execution layer:
- devices and queues;
- command recording and submission;
- memory, staging and residency;
- compute dispatch;
- the general GPU kernels the engine runs.

It runs on Vulkan and native Metal, with one validation layer for every backend.

**What it is not:**
- **Render planning:** frame graph, passes, materials and shaders belong to the rewritten renderer.
- **Machine-learning kernels:** these moved to NNJava (audit B20). NNJava is a consumer, not a fork.
  - It uses DynamisGPU's compute API, kernel kit, shader build, test harness, device-profile API, reusable
    CI workflow and general kernels.
  - DynamisGPU keeps those public and stable for it, as it does for the engine.
- **CPU math:** that belongs to Vectrix.
- **Window and surface lifecycle:** that belongs to DynamisWindow.

## Where it starts

These are in place after the restructure:
- The disciplined compute runtime: accuracy contracts, rounding controlled in the toolchain, validation
  layers in CI, a single Vulkan stack, and device profiles.
- The review's correctness bugs fixed.
- `dynamis-gpu-kernels`: general algorithms (scan, reduce, gather, elementwise), the former
  `vectrix-gpu` math kernels, and meshlet culling.
- `dynamis-gpu-noise` and the MeshForge connector.

## Milestones

| Milestone | Why it matters | Depends on |
|---|---|---|
| **R1. Data path** | MeshForge's zero-copy packing (roadmap ARCH-1) and streaming (Milestone D) need it. | Restructure |
| **R2. GPU-driven rendering kit** | The rewritten renderer and MeshForge's cluster LOD (Milestone C) need it. | R1 |
| **R3. Concurrency** | Multithreaded frame building and async compute. | R1 |
| **R4. Graphics execution for the renderer rewrite** | The rewritten renderer issues its work through this. | R2, R3, and the renderer's design |
| **R5. Robustness and tooling** | Continuous: diagnostics and profiling for DynamisDebug. | — |

### R1. Data path

- Uploads and downloads take a `MemorySegment` directly, without intermediate `byte[]` copies.
  `byte[]` overloads stay only as conveniences.
- Direct transfers into device-private buffers go through managed staging.
- Use 64-bit sizes everywhere:
  - remove the 2 GiB host-transfer cap;
  - buffers can exceed 4 GiB, because `maxBufferBytes` comes from the device's allocation and buffer
    limits, not `maxStorageBufferRange`;
  - storage-range limits apply only to bindings.
- Readback prefers cached host memory.
- Callers can supply workspaces.
- **Acceptance:**
  - an allocation test shows zero heap copies per upload in steady state;
  - upload throughput is within 10% of raw staging-copy bandwidth on each backend;
  - an 8 GiB buffer round-trips on a device that supports it.

### R2. GPU-driven rendering kit

All of these are kernels in `dynamis-gpu-kernels`, each with a CPU reference and conformance tests on every
backend:
- radix sort (keys, and keys with values) and segmented sort;
- prefix scan and stream compaction, with work-efficient decoupled look-back where the device supports it;
- instance culling (frustum and sphere) and meshlet culling (frustum and backface cone, from the
  restructure);
- HiZ: build a depth pyramid and test occlusion, two-phase so last frame's visible set seeds this frame;
- indirect-draw generation: multi-draw indirect, and mesh-shader task payloads where supported;
- the cluster-LOD cut kernel, implementing the data contract from MeshForge's roadmap item CLOD-4;
- VFX particle sorting moves onto the shared sort.

**Acceptance:**
- Every kernel matches its CPU reference.
- Culling and HiZ produce zero false culls against brute force.
- Throughput is reported in elements per second for each backend, and recorded as baselines.

### R3. Concurrency

- Command recording on multiple threads: one recorder per thread, submitted in order.
- Barriers only on real hazards. Bindings already declare read and write access, which replaces the
  global barrier before every command.
- Concurrent dispatch on Metal.
- Metal indirect command buffers for recorded work, so recordings aren't re-encoded every run.
- Async compute: separate queues with timeline semaphores and explicit cross-queue dependencies.
- **Acceptance:**
  - Synchronization validation is clean under stress tests.
  - Recording scales across threads (report the speed-up).
  - Results are bit-identical between serial and concurrent recording.

### R4. Graphics execution for the renderer rewrite

Scope it together with the renderer's design. Expected items:
- graphics pipelines using dynamic rendering;
- mesh shaders (`VK_EXT_mesh_shader` and Metal mesh shaders) with a compute fallback;
- bindless resources, with update-after-bind limits checked;
- texture upload and streaming hooks for DynamisTexture;
- sparse or residency-managed resources for virtual geometry and texture streaming;
- presentation execution on surfaces that DynamisWindow creates.

### R5. Robustness and tooling (continuous)

- Validation layers stay on in CI.
- Every kernel is compiled ahead of time.
- Kernel staleness is checked on every pull request.
- Device faults are reported.
- GPU timestamps and debug labels feed DynamisDebug's telemetry contracts.
- Shapes are fuzzed for every kernel.

## Principles

- One validation layer for every backend. No backend-only behaviour without a test on that backend.
- Every kernel has a CPU reference, and an accuracy or exactness contract that is checked in CI.
- Device-specific routing goes through measured device profiles, never adapter names.
- Code no available device can run doesn't ship. It is gated behind a profile or left out.
- Bundles only, with a pinned SHA-256. Releases are reproducible.
