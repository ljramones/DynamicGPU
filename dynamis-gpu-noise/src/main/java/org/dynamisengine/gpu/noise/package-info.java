/**
 * GPU noise: FastNoiseLite Nouveau's noise fields filled on the GPU (module {@code dynamis-gpu-noise}).
 * <ul>
 * <li>{@link org.dynamisengine.gpu.noise.GpuNoise}: plain and domain-warped 2D and 3D grids and fixed-w slices of plain 4D fields into a device buffer, or read
 * back into a {@code float[]}; created from a device and a {@code FastNoiseLite} or its settings words.</li>
 * <li>{@link org.dynamisengine.gpu.noise.GpuWorldNoise} prepares double-coordinate 2D tiles and 3D volumes for GPU sampling.</li>
 * <li>{@link org.dynamisengine.gpu.noise.GpuNoiseGraph} evaluates a compiled FastNoiseLite graph into a 2D or 3D scalar grid.</li>
 * <li>{@link org.dynamisengine.gpu.noise.GpuGridDerivatives} computes packed gradients and unit normals from scalar tiles and volumes already on the device.</li>
 * <li>{@link org.dynamisengine.gpu.noise.GpuNoiseReference}: the CPU float pipeline for the 2D and 3D accuracy contract.</li>
 * </ul>
 * <b>Where the shader comes from.</b> {@code src/main/slang/fastnoiselite.slang} is fastnoiselitenouveau 1.3.0's
 * {@code NoiseShaders.slangSource()}, copied verbatim; {@code NoiseSlangSourceTest} fails if it differs from the
 * library jar on the class path. After updating the library: copy the new source over it, run
 * {@code sh scripts/build-slang-kernels.sh} and commit the regenerated
 * {@code src/main/resources/org/dynamisengine/gpu/noise/kernels}.
 * <p>
 * <b>Docs.</b> {@code docs/primitives.md}, section "GPU noise ({@code dynamis-gpu-noise})": usage, precision contract
 * and rebuild steps. {@code docs/benchmarks-noise.md}: GPU against the CPU fills, measured.
 */
package org.dynamisengine.gpu.noise;
