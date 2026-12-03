package org.dynamisengine.gpu.noise;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.Checks;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;

/**
 * A prepared 2D tile or 3D volume of a double-coordinate world grid. Java prepares seed-independent
 * lattice coordinates once. Each GPU dispatch can sample another seed into the same or a different output.
 * Supports all six sources, sampling fractals, 3D rotations and cellular settings of the plain facade.
 * Use on the device's owner thread. Keep the window open until its recorded work completes.
 */
public final class GpuWorldNoise implements AutoCloseable {
    /** Grid coordinate at local index i is origin + (first + i) * step, evaluated in double. */
    public record Axis(double origin, double step, long first) {
        public Axis {
            if (!Double.isFinite(origin) || !Double.isFinite(step)) {
                throw new IllegalArgumentException("world grid origin and step must be finite");
            }
        }
        /** A window starting at sample index zero. */
        public Axis(double origin, double step) { this(origin, step, 0); }

        double coordinate(int i) {
            if (first > Long.MAX_VALUE - i) throw new IllegalArgumentException("world sample index overflows long");
            return origin + (double) (first + i) * step;
        }
    }

    private final GpuDevice device;
    private final GpuNoise.Settings settings;
    private final WorldCoordinates grid;
    private final GpuBuffer coordinates;
    private final NoiseReadback readback;
    private final ParameterLayout scalarLayout, analyticLayout;
    private final Dimensions groups;
    private final Map<String, GpuComputePipeline> pipelines = new HashMap<>();
    private boolean closed;

    /** Prepare an x-fastest tile. Adjacent tiles share axis origins and spacings and choose their first indices. */
    public static GpuWorldNoise prepare2D(GpuDevice device, FastNoiseLite noise, int width, int height, Axis x, Axis y) {
        return new GpuWorldNoise(device, noise, new int[]{width, height}, x, y);
    }

    /** Prepare an x-fastest volume. The z planes follow the y rows. */
    public static GpuWorldNoise prepare3D(GpuDevice device, FastNoiseLite noise, int width, int height, int depth,
            Axis x, Axis y, Axis z) {
        return new GpuWorldNoise(device, noise, new int[]{width, height, depth}, x, y, z);
    }

    private GpuWorldNoise(GpuDevice device, FastNoiseLite noise, int[] sizes, Axis... axes) {
        this.device = Checks.notNull(device, "device");
        settings = GpuNoise.Settings.of(Checks.notNull(noise, "noise"));
        var window = new WorldCoordinates(settings, sizes, true, axes);
        groups = GpuNoise.groups(device, window.width, window.height, window.depth);
        var caps = device.capabilities();
        if (window.points * Float.BYTES > Math.min(caps.maxBufferBytes(), caps.maxStorageRange())) {
            throw new IllegalArgumentException("world grid output exceeds the device storage range; use a smaller window");
        }
        String dimension = axes.length == 2 ? "2d" : "3d";
        scalarLayout = ParameterLayout.of(GpuNoise.KERNELS, "noise_world_" + dimension);
        analyticLayout = ParameterLayout.of(GpuNoise.KERNELS, "noise_world_analytic_" + dimension);
        readback = new NoiseReadback(device);
        var table = upload(window);
        if (table == null) {
            window = new WorldCoordinates(settings, sizes, false, axes);
            table = upload(window);
        }
        grid = window;
        coordinates = table;
    }

    /** A null result requests explicit cells per octave when the compact representation would lose precision. */
    private GpuBuffer upload(WorldCoordinates window) {
        var caps = device.capabilities();
        if (window.bytes > Math.min(caps.maxBufferBytes(), caps.maxStorageRange())) {
            throw new IllegalArgumentException("coordinate table needs " + window.bytes + " bytes; use a smaller grid window");
        }
        var table = device.allocate(new BufferDescriptor(window.bytes, EnumSet.of(BufferUsage.STORAGE, BufferUsage.MAP_WRITE),
                Placement.SHARED).withLabel("world-noise-coordinates"));
        boolean exact;
        try (var mapping = table.map(Access.WRITE)) {
            exact = window.write(mapping.bytes());
        } catch (RuntimeException | Error failure) {
            table.close();
            throw failure;
        }
        if (exact) return table;
        table.close();
        return null;
    }

    /** Number of scalar samples in each fill. */
    public long count() { return grid.points; }
    /** Size of the persistent lattice table, in bytes. */
    public long coordinateBytes() { return grid.bytes; }

    /** Record one fill into a device buffer, starting at the given float element. */
    public GpuCommandEncoder encode(GpuCommandEncoder encoder, int seed, GpuBuffer out, long offset) {
        return encode(encoder, seed, out, offset, false);
    }

    /** Write interleaved value and world-space partial derivatives from this window, at a float offset. */
    public GpuCommandEncoder encodeWithGradient(GpuCommandEncoder encoder, int seed, GpuBuffer out, long offset) {
        return encode(encoder, seed, out, offset, true);
    }

    private GpuCommandEncoder encode(GpuCommandEncoder encoder, int seed, GpuBuffer out, long offset, boolean analytic) {
        open();
        Checks.notNull(encoder, "encoder");
        Checks.range(out, offset, elements(analytic), Float.BYTES, "output");
        var layout = analytic ? analyticLayout : scalarLayout;
        String kernel = layout.kernel();
        var block = layout.block().i32("seed", seed).i32("octaves", grid.octaves)
                .f32("gain", settings.gain()).f32("weightedStrength", settings.weightedStrength())
                .f32("pingPongStrength", settings.pingPongStrength()).f32("cellularJitter", settings.cellularJitter())
                .i32("cellularDistanceFunction", settings.cellularDistanceFunction().ordinal())
                .i32("cellularReturnType", settings.cellularReturnType().ordinal())
                .i32("noiseType", settings.noiseType().ordinal()).i32("fractalType", settings.fractalType().ordinal())
                .u32("width", grid.width).u32("height", grid.height).u32("depth", grid.depth).u32("offset", offset)
                .u32("octaveStride", grid.octaveShift < 0 ? grid.stride : 0).i32("octaveShift", grid.octaveShift)
                .u32("separateAxes", grid.separateAxes ? 1 : 0);
        if (analytic) {
            block.f32("frequency", settings.frequency()).i32("rotationType3D", settings.rotationType3D().ordinal())
                    .f32("lacunarity", settings.lacunarity());
        }
        var pipeline = pipelines.computeIfAbsent(kernel, name -> {
            Map<String, Object> constants = Map.of("NOISE_TYPE", settings.noiseType().ordinal(),
                    "FRACTAL_TYPE", settings.fractalType().ordinal());
            return device.pipeline(GpuNoise.KERNELS.pipeline(name, List.of(Access.READ, Access.WRITE),
                    Set.of(GpuCapabilities.FP32, GpuCapabilities.INT32), Set.of(), constants));
        });
        return encoder.dispatch(pipeline, Map.of(0, coordinates, 1, out), block.bytes(), groups, kernel);
    }

    /** Sample the captured facade seed and return the completed Java array. */
    public float[] fill() { return fill(settings.seed()); }

    /** Sample the supplied seed and return the completed Java array. */
    public float[] fill(int seed) {
        float[] dest = new float[NoiseReadback.mappedCount(elements(false))];
        fill(seed, dest, 0);
        return dest;
    }

    /** Sample the supplied seed into a caller-owned array from element offset. */
    public void fill(int seed, float[] dest, int offset) {
        readback.fill(NoiseReadback.mappedCount(elements(false)), dest, offset, (e, b) -> encode(e, seed, b, 0));
    }

    /** Sample the captured seed and return packed value and gradient records. */
    public float[] fillWithGradient() { return fillWithGradient(settings.seed()); }

    /** Sample a supplied seed and return packed value and gradient records. */
    public float[] fillWithGradient(int seed) {
        float[] dest = new float[NoiseReadback.mappedCount(elements(true))];
        fillWithGradient(seed, dest, 0);
        return dest;
    }

    /** Copy the packed records into a reusable array at the given float offset. */
    public void fillWithGradient(int seed, float[] dest, int offset) {
        readback.fill(NoiseReadback.mappedCount(elements(true)), dest, offset, (e, b) -> encodeWithGradient(e, seed, b, 0));
    }

    private long elements(boolean analytic) {
        open();
        if (analytic) GpuNoise.checkGradientScale(settings);
        return grid.points * (analytic ? grid.dimensions + 1 : 1);
    }

    private void open() { if (closed) throw new IllegalStateException("world noise window is closed"); }

    @Override public void close() {
        if (closed) return;
        closed = true;
        for (var pipeline : pipelines.values()) pipeline.close();
        pipelines.clear();
        coordinates.close();
        readback.close();
    }
}
