# Proposed ADR 0001 · GPU memory for Terrain and Sky

**Status** Proposed for owner review. W6 delivers a design. Implementation requires a separate decision.

## Decision and scope

**D2.** DynamisGPU owns image, sampler and buffer allocation, transfer, synchronization and retirement. Expose image and sampler resources alongside the existing buffer API in `dynamis-gpu-api`. Terrain owns height, normal and splat semantics. Sky owns LUT dimensions, formats and update schedules. Both retain ownership of their rendering passes. This follows the engine's `docs/architecture/subsystem-authority.md` assignment of staging and GPU resources to DynamisGPU.

**D3.** Terrain, Sky and VFX may continue to use Vulkan-specific helpers inside their Vulkan modules. The proposed API admits a native Metal backend. A Metal port of any Layer 4 renderer requires a separate use case and review. VFX has no migration in this decision. Keep the existing Terrain-to-Sky Vulkan dependency for separate review (D5).

## Requirements from today's clients

- Terrain's `GpuMemoryOps` takes a byte size per pixel, creates 2D images, buffers and a sampler, and returns objects backed by Java arrays. `TerrainGpuContext.allocate` constructs a no-op backend adapter. Its uploads replace arrays. Four bytes per texel can mean a float height, two signed normal components, or four splat weights. Call sites must specify the actual format.
- Sky's `lut/GpuMemoryOps` accepts explicit formats and creates 2D and 3D images. Its interface has no buffer or sampler operation. `LwjglGpuMemoryOps.destroyImage` currently has an empty body. Its 3D allocation calls a shared helper whose current extent depth is fixed at 1. The aerial LUT requires 32 actual slices. Both defects must be exercised by migration tests.
- The renderer must bind resources allocated on its own logical device. An independently opened Vulkan device cannot supply usable handles to the renderer. Simulation continues to read CPU `HeightmapData`. Visual-resource readback is an explicit diagnostic operation.

## Proposed contract

Use the existing package `org.dynamisengine.gpu.api.compute` and keep the existing `GpuDevice.allocate(BufferDescriptor)`, `GpuBuffer`, `Placement`, `GpuCommandEncoder`, `GpuSubmission` and fences. Proposed types live in files of the same name under this package.

| File and proposed API | Responsibility |
|---|---|
| `ImageDescriptor.java` | Immutable shape (2D or 3D), width, height, depth, pixel format and usage set. Nested enums cover dimensions, formats and uses. Start with one mip and one layer, with positive bounded extents and depth 1 for 2D. Include R8_UNORM, R32_FLOAT, RG16_SNORM, RGBA8_UNORM and RGBA16_FLOAT. Require explicit sampled, storage and transfer usage as appropriate. |
| `SamplerDescriptor.java` | Immutable min/mag filters and U/V/W addressing, with nested enums for nearest/linear and clamp/repeat. Validate filter support for the image format when binding. |
| `GpuImage.java`, `GpuSampler.java` | Typed, device-owned, closeable resources. An image exposes its descriptor. Samplers have independent lifetimes and can be shared. |
| `GpuDevice.java`, `GpuCapabilities.java` | Create images and samplers. Report supported dimension/format/usage combinations and limits. Reject unsupported formats, dimensions and sizes before allocation. Preserve compatibility for backends without image support. |
| `GpuCommandEncoder.java` | Record staging-buffer-to-image uploads and image-to-buffer diagnostics. Describe region, byte offset, row pitch and slice pitch. Validate ranges with checked arithmetic. Backends handle row alignment and subresource transitions. |
| `GpuInterop.java` | Add borrowed native image/view and sampler handles alongside native buffer ranges. Limit access to compatible devices. Associate handle use with the owner's submission completion. |

The device owner thread creates and closes resources. A submission holds references to everything it uses until completion. External renderer submissions must retain owners until their completion fence signals. Release destroys dependent views before images and their memory. On partial allocation failure, release previously created resources in reverse order. Repeated close and device shutdown must be safe. Expose a capability error or allocation error to production callers when a request fails.

## Backend mapping

| Resource | Vulkan | Metal |
|---|---|---|
| Image | Image with the requested extent, VkFormat and usage, device memory, and an image view of matching dimension. Transition layouts at transfer and sampling boundaries. | Private MTLTexture with matching pixel format, texture type 2D/3D and shader-read/write usages. Set actual 3D depth and use staged blits with validated row/slice strides. |
| Sampler | VkSampler with explicit filters and address modes. | MTLSamplerState with matching descriptor. |
| Buffer and interop | Existing compute allocation and staging. Bind exported ranges at their offsets. Export device-compatible image views for descriptors. | Existing Metal buffer allocator, staging and offsets. Export borrowed MTLTexture and MTLSamplerState references. |

Backend work belongs in `dynamis-gpu-api/.../compute/spi/ComputeDevice.java` (validation, ownership and retirement) and `ComputeDriver.java` (backend operations). Vulkan work belongs in `dynamis-gpu-vulkan/.../vulkan/compute/VulkanComputeDriver.java` and `.../vulkan/memory/VulkanImageOps.java` / `VulkanImageAlloc.java`. Metal work belongs in `dynamis-gpu-metal/.../metal/MetalDriver.java`, `MetalNative.java` and `src/main/native/dynamis_metal.m`. The mock implementation belongs in `dynamis-gpu-test/.../test/compute/MockComputeProvider.java` and shared acceptance cases in `ComputeConformance.java`.

## Production wiring and migration order

1. **DynamisGPU.** Add the types above, mock coverage and native implementations. Validate a multi-slice upload/readback, sampled/storage support, pitch errors, cross-device rejection, submission lifetime, failed allocation rollback and zero live resources after teardown. Run native Vulkan and Metal conformance before advertising image capabilities.
2. **Sky.** Under `dynamissky-vulkan/src/main/java/org/dynamisengine/sky/vulkan`, retain `lut/GpuMemoryOps.java` as a temporary client interface. Add `lut/DynamisGpuMemoryOps.java` to map the format and shape to owned resources, translate borrowed Vulkan view handles at the boundary and close owners. Migrate `lut/SkyLutResources.java`, `VulkanSkyService.java`, `integration/VulkanSkyIntegration.java` and `integration/SkyRenderBridgeProvider.java`. Pass the renderer-owned DynamisGPU device in the production factory. Retire `lut/LwjglGpuMemoryOps.java` once its callers use the new factory. Use the established `lut/FakeGpuMemoryOps.java` test seam for unit tests. Verify the aerial LUT's first and last slices, unchanged descriptor binding, and teardown.
3. **Terrain.** Under `dynamisterrain-vulkan/src/main/java/org/dynamisengine/terrain/vulkan`, keep `GpuMemoryOps.java` as the migration seam. Introduce `DynamisGpuMemoryOps.java` and `internal/gpu/DynamisTerrainGpuBackendAdapter.java` backed by the *same* renderer-owned device and submission queue. Add a production factory in `integration/VulkanTerrainIntegration.java` which receives that device and passes both adapters explicitly to `TerrainGpuContext.java`. Make production initialization fail if the backend or required formats are unavailable. Reserve `InMemoryGpuMemoryOps.java` and `internal/gpu/NoopTerrainGpuBackendAdapter.java` for explicit test construction. Keep `internal/gpu/TerrainGpuBackendAdapter.java` as the sampler/interop seam during migration.
4. **Terrain transfers.** Adapt `GpuImage2D.java` and `GpuBuffer.java` to delegate native uploads and binding through typed owners. Retain byte arrays only in the explicit in-memory path. Give `TerrainGpuContext.java` explicit formats for each texture and a submission lifetime for tile uploads. Preserve the descriptor bindings in `water/WaterDescriptorSets.java` and `foliage/FoliageDescriptorSets.java` through the temporary interfaces. Verify an uploaded tile on the host renderer's Vulkan device, separate live tiles, destruction after the last draw, and identical CPU collision heights.
5. **Remove seams in a later change** once both consumers pass hardware tests. During this proposal existing pass call sites can continue through their wrappers. Keep CPU noise authoritative for physics, AI, placement and replay.

Review the resource descriptors, how the host shares its logical device, the retirement contract, and the two client migration gates before scheduling implementation.
