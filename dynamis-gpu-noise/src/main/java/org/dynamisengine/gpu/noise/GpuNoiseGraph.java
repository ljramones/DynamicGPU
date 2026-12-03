package org.dynamisengine.gpu.noise;

import com.cognitivedynamics.noisegen.graph.NoiseNode;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.Checks;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.gpu.noise.GpuNoise.Grid2D;
import org.dynamisengine.gpu.noise.GpuNoise.Grid3D;

/**
 * A compiled FastNoiseLite node graph. Each grid runs in one dispatch, evaluating shared nodes once per
 * point. Reuse the graph across grid shapes, seeds and both dimensions. Like GpuNoise, use each instance
 * on one thread. Close it when finished.
 *
 * <p>Supports simplex (both variants and all rotations), Perlin, Value, ValueCubic, Cellular, settings
 * sources, constants, arithmetic (add, subtract, multiply, min, max), absolute value, inversion, clamp
 * and blend. The supplied seed overrides each source's configured seed, as in NoiseNode.evaluate2D/3D.
 * Coordinates, parameters and arithmetic are FP32. The per-point program holds up to 32 simultaneously
 * live values. Unsupported node types and graphs exceeding that storage are rejected at compile time.
 */
public final class GpuNoiseGraph implements AutoCloseable {
    private static final String TILE = "noise_graph_2d", VOLUME = "noise_graph_3d";
    private static final ParameterLayout TILE_LAYOUT = ParameterLayout.of(GpuNoise.KERNELS, TILE);
    private static final ParameterLayout VOLUME_LAYOUT = ParameterLayout.of(GpuNoise.KERNELS, VOLUME);

    private final GpuDevice device;
    private final GraphProgram graph;
    private final GpuBuffer program;
    private final NoiseReadback readback;
    private final Map<String, GpuComputePipeline> pipelines = new HashMap<>();
    private boolean closed;

    /** Compiles the root and uploads the immutable program once. */
    public static GpuNoiseGraph compile(GpuDevice device, NoiseNode root) {
        return new GpuNoiseGraph(Checks.notNull(device, "device"), GraphProgram.compile(root));
    }

    private GpuNoiseGraph(GpuDevice device, GraphProgram graph) {
        this.device = device;
        this.graph = graph;
        readback = new NoiseReadback(device);
        program = device.allocate(new BufferDescriptor(graph.bytes(), EnumSet.of(BufferUsage.STORAGE, BufferUsage.MAP_WRITE),
                Placement.SHARED).withLabel("noise-graph-program"));
        try (var mapping = program.map(Access.WRITE)) {
            graph.write(mapping.bytes());
        } catch (RuntimeException | Error failure) {
            program.close();
            throw failure;
        }
    }

    /** Records a row-major scalar tile. Offset counts floats in out. */
    public GpuCommandEncoder encode2D(GpuCommandEncoder encoder, int seed, Grid2D grid, GpuBuffer out, long offset) {
        open();
        Checks.notNull(grid, "grid");
        return encode(encoder, seed, grid.width(), grid.height(), 1, grid.maxAbs(), out, offset, TILE,
                TILE_LAYOUT.block().f32("originX", grid.originX()).f32("originY", grid.originY())
                        .f32("stepX", grid.stepX()).f32("stepY", grid.stepY()));
    }

    /** Records a scalar volume with X varying fastest, then Y and Z. Offset counts floats in out. */
    public GpuCommandEncoder encode3D(GpuCommandEncoder encoder, int seed, Grid3D grid, GpuBuffer out, long offset) {
        open();
        Checks.notNull(grid, "grid");
        return encode(encoder, seed, grid.width(), grid.height(), grid.depth(), grid.maxAbs(), out, offset, VOLUME,
                VOLUME_LAYOUT.block().f32("originX", grid.originX()).f32("originY", grid.originY()).f32("originZ", grid.originZ())
                        .f32("stepX", grid.stepX()).f32("stepY", grid.stepY()).f32("stepZ", grid.stepZ()));
    }

    private GpuCommandEncoder encode(GpuCommandEncoder encoder, int seed, int width, int height, int depth, double reach,
                                     GpuBuffer out, long offset, String kernel, ParameterLayout.Block block) {
        Checks.notNull(encoder, "encoder");
        Checks.range(out, offset, (long) width * height * depth, Float.BYTES, "output");
        graph.checkReach(reach);
        var groups = GpuNoise.groups(device, width, height, depth);
        block.i32("seed", seed).u32("instructions", graph.instructions).u32("offset", offset).u32("width", width).u32("height", height);
        var pipeline = pipelines.computeIfAbsent(kernel, k -> device.pipeline(GpuNoise.KERNELS.pipeline(k,
                List.of(Access.READ, Access.WRITE), Set.of(GpuCapabilities.FP32, GpuCapabilities.INT32), Set.of(), Map.of())));
        return encoder.dispatch(pipeline, Map.of(0, program, 1, out), block.bytes(), groups, kernel);
    }

    /** Returns the contents of a tile after GPU completion. */
    public float[] fill2D(int seed, Grid2D grid) {
        open();
        float[] dest = new float[Math.toIntExact(Checks.notNull(grid, "grid").count())];
        fill2D(seed, grid, dest, 0);
        return dest;
    }

    /** Copies a completed tile into dest starting at offset. */
    public void fill2D(int seed, Grid2D grid, float[] dest, int offset) {
        open();
        readback.fill(Checks.notNull(grid, "grid").count(), dest, offset, (e, b) -> encode2D(e, seed, grid, b, 0));
    }

    /** Returns the contents of a volume after GPU completion. */
    public float[] fill3D(int seed, Grid3D grid) {
        open();
        float[] dest = new float[Math.toIntExact(Checks.notNull(grid, "grid").count())];
        fill3D(seed, grid, dest, 0);
        return dest;
    }

    /** Copies a completed volume into dest starting at offset. */
    public void fill3D(int seed, Grid3D grid, float[] dest, int offset) {
        open();
        readback.fill(Checks.notNull(grid, "grid").count(), dest, offset, (e, b) -> encode3D(e, seed, grid, b, 0));
    }

    private void open() { if (closed) throw new IllegalStateException("GpuNoiseGraph is closed"); }

    @Override public void close() {
        if (closed) return;
        closed = true;
        for (var pipeline : pipelines.values()) pipeline.close();
        program.close();
        readback.close();
    }
}
