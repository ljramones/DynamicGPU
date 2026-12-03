# Graphics pipeline ownership and native backend parity

## Decision

Native Metal and Vulkan are first-class execution targets. MoltenVK exercises the Vulkan implementation on Apple hardware. Each supported rendering operation needs evidence from the native Metal implementation as well. Applications may select a backend explicitly and standalone geometry and simulation remain usable on the CPU.

| Owner | Input | Output and responsibility |
|---|---|---|
| Vectrix | Numeric values and geometric primitives | Shared vector, matrix, interpolation, projection and intersection operations. Feature modules supply domain parameters and tolerance policies. |
| MeshForge | Authored or procedural geometry | Packed vertices, indices and draw ranges. DynamisGPU owns the single connector from these payloads. |
| DynamisGPU | Shader stages, resource descriptions, bindings, pass descriptions and commands | Device capabilities, backend shader compilation and reflection, resource allocation and upload, pipeline state, drawing, submission, completion and deferred release. |
| Sky | Atmosphere settings, time, camera and weather | Sky state, atmospheric LUT semantics and the background and celestial pass definitions and shader algorithms. |
| Terrain | Heightfields, authored layers and the camera | Tile contents, streaming, LOD policy, materials and terrain pass definitions and shader algorithms. |
| VFX | Effects, emitters, particles and frame inputs | Particle simulation and the billboard, ribbon, mesh and decal pass definitions and shader algorithms. |
| Renderer host | Feature outputs, render targets and a device | Composition, global pass order, presentation and frame lifetime. |

Keep feature algorithms in their owner’s sources. Build the backend representations from that source wherever the shader toolchain supports it. Physical bindings and resource limits are backend-specific. Carry the actual table capacity and binding map into pipeline creation. A host can add a sky, terrain or VFX adapter without making a lower-level library import that host.

## Existing implementation

DynamisGPU 1.16.0 implements device-owned images, buffers, samplers, transfers, leases and native handles for both backends. Its compute encoder supports buffer-bound compute dispatches. A shared graphics pass encoder, graphics pipeline interface and shader-visible texture binding contract are still needed for these feature passes. The Vulkan raw command-buffer integration is specific to Vulkan. [Resource decision](0001-layer4-gpu-memory.md)

Terrain’s integration test records a real Vulkan offscreen draw from a retained height tile after unload. That low-level test contains reusable pipeline, descriptor and submission setup. The expected height and unload scenario belong in Terrain. Sky’s native test uploads and reads all 32 aerial LUT slices. Some Sky production passes remain scaffolds. For example, the background pass counts recordings and the transmittance baker writes a diagnostic center pixel in Java. Neither exercise proves that a complete native sky frame was drawn. [Terrain native test](https://github.com/ljramones/DynamisTerran/blob/b5509d856c127e177e492066262e5b0f2b2a56af/dynamisterrain-vulkan/src/test/java/org/dynamisengine/terrain/vulkan/TerrainHeightDraw.java) · [Sky background pass](https://github.com/ljramones/DynamisSky/blob/b630cbdf02064629cc02a4dee30e3727047df8b1/dynamissky-vulkan/src/main/java/org/dynamisengine/sky/vulkan/pass/SkyBackgroundPass.java)

## First implementation and acceptance

1. Implement the smallest shared render pass that draws a triangle, samples an owned image and writes to an offscreen attachment. Supply the vertex and fragment stages, attachment format and load/store actions, viewport, typed resource bindings and draw arguments. Implement it in both DynamisGPU backends. Preserve the renderer’s device, queue ordering and resource lifetimes. Report unsupported capabilities at pipeline construction.
2. Run that pass on native Metal, native Vulkan and MoltenVK. Sample a known texel, read back the rendered output, and verify the expected value and fence lifetime. Compare public results and define format-specific tolerances. A compiled shader or a successful command submission alone cannot establish pixel parity.
3. Have Terrain drive the same pass from its retained-tile scenario. Have Sky drive it from a LUT with distinguishable depth slices. Replace feature-local raw GPU setup as the shared operations become available. Add storage-image compute binding before moving the atmospheric bake from its CPU diagnostic to executable shaders.
4. Migrate successive feature passes with representative output tests. Cover foliage descriptor indexing, terrain LOD selection and indirect draws, sky background and celestial draws, and VFX simulation, sorting and rendering. Verify nonuniform texture indexing, clip-depth convention, attachment formats, resource lifetime and unsupported-feature behavior on each backend.
5. When code in multiple stages performs a general mathematical operation, check Vectrix first. Keep domain equations, immutable API records and units in the feature module. Check edge behavior and numerical tolerances before replacing implementations.

## Shader checks

Use `python3 scripts/check-graphics-shaders.py <shader-directory>` to compile GLSL and validate Vulkan 1.1 SPIR-V. With `--metal` the same tool translates the stages to MSL, compiles each function on an actual Apple GPU and creates compute pipeline state. It needs glslangValidator, spirv-val, SPIRV-Cross, Swift and Metal. A Metal argument-buffer specialization can be supplied as `--metal-define foliage.frag FOLIAGE_TEXTURE_COUNT=7` for a seven-entry test table. Production uses the bound table capacity. Vertex and fragment image comparisons require the render-pass tests above.

The Apple hardware CI job checks pinned Sky, Terrain and VFX source revisions. Update a feature revision there when its shaders change. The checkouts are CI inputs and add no Maven dependencies to DynamisGPU.
