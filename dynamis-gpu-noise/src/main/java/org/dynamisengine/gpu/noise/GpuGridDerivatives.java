package org.dynamisengine.gpu.noise;

import java.util.List;
import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.kit.Checks;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.gpu.noise.GpuNoise.Grid2D;
import org.dynamisengine.gpu.noise.GpuNoise.Grid3D;

/**
 * Computes derivatives of device-resident scalar samples with a single compute dispatch.
 * The input and output are nonoverlapping storage bindings on this device. Samples are X-fastest,
 * output vectors are tightly packed, and both offsets are measured in floats.
 *
 * <p>Spacing is signed and measured in world units. Interior samples use centered differences,
 * edges use one-sided differences, and a singleton axis has slope zero. Both the input values and
 * the resulting slopes should be finite. The grid origin does not enter the differences.
 * Record immediately after {@link GpuNoise#encode2D} or {@link GpuNoise#encode3D} on the same encoder.
 */
public final class GpuGridDerivatives implements AutoCloseable {
    private static final String KERNEL = "grid_derivatives";
    private final GpuDevice device;
    private final ParameterLayout layout;
    private final GpuComputePipeline pipeline;
    private boolean closed;

    /** Creates the pipeline for gradients and normals in either dimension. */
    public GpuGridDerivatives(GpuDevice device) {
        this.device = Checks.notNull(device, "device");
        layout = ParameterLayout.of(GpuNoise.KERNELS, KERNEL);
        pipeline = device.pipeline(GpuNoise.KERNELS.pipeline(KERNEL, List.of(Access.READ, Access.WRITE),
                Set.of(GpuCapabilities.FP32, GpuCapabilities.INT32), Set.of(), Map.of()));
    }

    /** Writes two floats per sample, dx and dy. */
    public GpuCommandEncoder encodeGradients2D(GpuCommandEncoder encoder, Grid2D grid,
                                               GpuBuffer values, long inputOffset, GpuBuffer dest, long destOffset) {
        Checks.notNull(grid, "grid");
        return encode(encoder, grid.width(), grid.height(), 1, grid.stepX(), grid.stepY(), 0,
                false, false, 1, values, inputOffset, dest, destOffset);
    }

    /** Writes unit XYZ normals to the surface z = heightScale * value. */
    public GpuCommandEncoder encodeHeightNormals2D(GpuCommandEncoder encoder, Grid2D grid, float heightScale,
                                                   GpuBuffer values, long inputOffset, GpuBuffer dest, long destOffset) {
        Checks.notNull(grid, "grid");
        return encode(encoder, grid.width(), grid.height(), 1, grid.stepX(), grid.stepY(), 0,
                false, true, heightScale, values, inputOffset, dest, destOffset);
    }

    /** Writes three floats per sample, dx, dy and dz. */
    public GpuCommandEncoder encodeGradients3D(GpuCommandEncoder encoder, Grid3D grid,
                                               GpuBuffer values, long inputOffset, GpuBuffer dest, long destOffset) {
        Checks.notNull(grid, "grid");
        return encode(encoder, grid.width(), grid.height(), grid.depth(), grid.stepX(), grid.stepY(), grid.stepZ(),
                true, false, 1, values, inputOffset, dest, destOffset);
    }

    /** Writes normalized density gradients. A gradient shorter than 1e-4 gives (0, 1, 0). */
    public GpuCommandEncoder encodeSurfaceNormals3D(GpuCommandEncoder encoder, Grid3D grid,
                                                    GpuBuffer values, long inputOffset, GpuBuffer dest, long destOffset) {
        Checks.notNull(grid, "grid");
        return encode(encoder, grid.width(), grid.height(), grid.depth(), grid.stepX(), grid.stepY(), grid.stepZ(),
                true, true, 1, values, inputOffset, dest, destOffset);
    }

    private GpuCommandEncoder encode(GpuCommandEncoder encoder, int width, int height, int depth,
                                     float stepX, float stepY, float stepZ, boolean volume, boolean normals,
                                     float heightScale, GpuBuffer values, long inputOffset, GpuBuffer dest, long destOffset) {
        if (closed) throw new IllegalStateException("GpuGridDerivatives is closed");
        Checks.notNull(encoder, "encoder");
        if ((width > 1 && stepX == 0) || (height > 1 && stepY == 0) || (depth > 1 && stepZ == 0)) {
            throw new IllegalArgumentException("A sampled axis must have nonzero spacing");
        }
        if (!Float.isFinite(heightScale)) throw new IllegalArgumentException("heightScale must be finite");
        long points = (long) width * height * depth;
        Checks.range(values, inputOffset, points, Float.BYTES, "values");
        Checks.range(dest, destOffset, points * (volume || normals ? 3 : 2), Float.BYTES, "dest");
        var groups = GpuNoise.groups(device, width, height, depth);
        var params = layout.block()
                .u32("width", width).u32("height", height).u32("depth", depth)
                .u32("inputOffset", inputOffset).u32("outputOffset", destOffset)
                .u32("volume", volume ? 1 : 0).u32("normals", normals ? 1 : 0)
                .f32("stepX", stepX).f32("stepY", stepY).f32("stepZ", stepZ).f32("heightScale", heightScale);
        return encoder.dispatch(pipeline, Map.of(0, values, 1, dest), params.bytes(), groups, KERNEL);
    }

    @Override public void close() {
        if (!closed) {
            closed = true;
            pipeline.close();
        }
    }
}
