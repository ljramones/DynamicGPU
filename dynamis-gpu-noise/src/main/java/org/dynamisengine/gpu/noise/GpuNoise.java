package org.dynamisengine.gpu.noise;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import com.cognitivedynamics.noisegen.shaders.NoiseShaders;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.api.compute.Dimensions;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.KernelLibrary;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract;
import org.dynamisengine.gpu.api.compute.kit.Checks;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;

/**
 * FastNoiseLite noise on the GPU: 2D grids, 3D grids and domain-warped grids, computed by FastNoiseLite
 * Nouveau's Slang port ({@code NoiseShaders.slangSource()} of fastnoiselitenouveau 1.3.0, copied into this module's
 * {@code src/main/slang}) for every noise type, fractal type, 3D rotation, cellular variant and warp mode the facade
 * has in 2D and 3D. Results stay in a device buffer ({@link #encode2D}, {@link #encode3D}), or the convenience
 * methods ({@link #fill2D}, {@link #fill3D}) run, wait and read back into a {@code float[]}.
 *
 * <p>A plain instance can write the value and all world-space partial derivatives together with
 * {@link #encodeWithGradient2D} or {@link #encodeWithGradient3D}. The x-fastest output contains three
 * floats per 2D sample and four per 3D sample, in the order value, dx, dy and (in 3D) dz.
 *
 * <p>A plain instance also samples an xyz slice of the four-dimensional field at a per-dispatch w
 * ({@link #encode4D}, {@link #fill4D}). The bridge implements the Java facade's 4D lattice and fractal rules in FP32.
 *
 * <pre>{@code
 * FastNoiseLite noise = new FastNoiseLite(1337);
 * noise.SetFractalType(FastNoiseLite.FractalType.FBm);
 * try (GpuNoise gpu = GpuNoise.create(device, noise)) {
 *     var grid = new GpuNoise.Grid2D(1024, 1024, 0f, 0f, 1f, 1f);
 *     float[] heights = gpu.fill2D(grid);                      // read back
 *     gpu.encode2D(encoder, grid, deviceBuffer, 0);            // or stay on the GPU
 * }
 * }</pre>
 *
 * <b>Instances.</b> An instance snapshots its settings ({@link Settings}, the facade's 16 settings words) at creation;
 * later changes to the facade do not reach it. Its pipeline is compiled on first use, specialized for the noise type
 * and fractal type (and the warp's mode and type), so the backend compiler folds the other generators away. Like the
 * device, an instance is used from the device's owner thread.
 *
 * <p><b>Coordinates.</b> Grid point {@code (x, y[, z])} is at {@code origin + float(index) * step} per axis, computed
 * in float on the device. Grid dimensions are at most {@code 2^24} (so every index is an exact float), the grid's
 * elements from {@code offset} must fit 32-bit indices, and {@code |coordinate * frequency * scale|} must stay below
 * {@code 2^30}, where {@code scale} is {@code lacunarity^(octaves - 1)} for fractals: lattice cells are 32-bit ints on
 * the GPU.
 *
 * <p><b>Accuracy</b> ({@link #contract}). The GPU computes in float, where the Java facade keeps world coordinates in
 * double until it reaches the lattice. For 2D and 3D grids:
 * <ol>
 * <li><b>Float pipeline.</b> The result equals {@link GpuNoiseReference}, the same float coordinate pipeline evaluated
 * on the CPU with the facade's own generator classes, within {@link #tolerance}: {@code 2^-100} (flushed subnormals,
 * as on Apple GPUs) plus, where the configuration evaluates a device division or square root (fractal bounding,
 * domain warp, Euclidean cellular distances, {@code Distance2Div}), {@code (8 + 4 octaves) 2^-24 (1 + |v|)}. Measured
 * on an M4 Max (native Metal and MoltenVK): bit for bit, but for the sign of a few zero results (-0 for +0, equal
 * values).</li>
 * <li><b>Against the facade</b> ({@code FastNoiseLite.fillGrid2D/3D}, {@code DomainWarp} then {@code GetNoise}): the
 * difference is the float coordinate rounding times the field's slope, so it grows with {@code |coordinate *
 * frequency|}: mostly within 5.2e-5 for |coordinate| up to 1e3 and 4.2e-4 up to 1e4 (fastnoiselitenouveau's
 * docs/SHADERS.md, and docs/primitives.md here). Single points can differ by more where the facade's own field
 * jumps: 3D OpenSimplex2, as in upstream FastNoiseLite, is discontinuous by up to about 0.005 at some points, and
 * fractals amplify it (0.0114 measured with PingPong). Cellular {@code CellValue} is discontinuous at cell borders, so
 * a point within that rounding of a border can take the neighbouring cell's value. For large worlds, rebase
 * coordinates near the origin.</li>
 * </ol>
 *
 * <p>See {@code docs/primitives.md} ("GPU noise") for rebuilding the kernels after a library update, and
 * {@code docs/benchmarks-noise.md} for measured throughput against the CPU fills.
 */
public final class GpuNoise implements AutoCloseable {
    static final KernelLibrary KERNELS = KernelLibrary.load(GpuNoise.class, "kernels", "kernels.properties", "dynamisgpu.noise.");
    static final String GRID_2D = "noise_grid_2d", GRID_3D = "noise_grid_3d", WARP_2D = "noise_warp_grid_2d", WARP_3D = "noise_warp_grid_3d";
    static final String ANALYTIC_2D = "noise_analytic_2d", ANALYTIC_3D = "noise_analytic_3d";
    static final String SLICE_4D = "noise_slice_4d";
    /** Threads per group along x, the kernels' local size. */
    static final int GROUP = 64;
    /** The largest grid dimension: every index converts to float exactly. */
    public static final int MAX_DIMENSION = 1 << 24;
    /** The largest {@code |coordinate * frequency * scale|} accepted: GPU lattice cells are 32-bit ints. */
    public static final double MAX_LATTICE = 0x1p30;
    /** Package-private switch for benchmarks: compile the generic (unspecialized) kernels instead. */
    static boolean specialize = true;
    private static final String[] SETTING_FIELDS = {"seed", "frequency", "noiseType", "rotationType3D", "fractalType",
        "octaves", "lacunarity", "gain", "weightedStrength", "pingPongStrength", "cellularDistanceFunction",
        "cellularReturnType", "cellularJitter", "domainWarpType", "domainWarpAmp", "reserved"};

    /**
     * The facade's 16 settings words ({@code NoiseShaders.settingsWords}): seed, frequency, noise type, 3D rotation,
     * fractal type, octaves, lacunarity, gain, weighted strength, ping-pong strength, cellular distance function,
     * cellular return type, cellular jitter, domain warp type, domain warp amplitude and a reserved word. Enum fields
     * hold the ordinals of the {@link FastNoiseLite} enums.
     */
    public record Settings(int[] words) {
        public Settings {
            words = words.clone();
            if (words.length != NoiseShaders.SETTINGS_WORDS) {
                throw new IllegalArgumentException("settings have " + NoiseShaders.SETTINGS_WORDS + " words, got " + words.length);
            }
            ordinal(words, 2, FastNoiseLite.NoiseType.values().length, "noise type");
            ordinal(words, 3, FastNoiseLite.RotationType3D.values().length, "rotation type");
            ordinal(words, 4, FastNoiseLite.FractalType.values().length, "fractal type");
            ordinal(words, 10, FastNoiseLite.CellularDistanceFunction.values().length, "cellular distance function");
            ordinal(words, 11, FastNoiseLite.CellularReturnType.values().length, "cellular return type");
            ordinal(words, 13, FastNoiseLite.DomainWarpType.values().length, "domain warp type");
            if (words[5] < 1) throw new IllegalArgumentException("octaves must be positive: " + words[5]);
            for (int i : new int[] {1, 6, 7, 8, 9, 12, 14}) {
                if (!Float.isFinite(Float.intBitsToFloat(words[i]))) {
                    throw new IllegalArgumentException(SETTING_FIELDS[i] + " must be finite: " + Float.intBitsToFloat(words[i]));
                }
            }
        }

        /** A snapshot of the facade's settings. */
        public static Settings of(FastNoiseLite noise) { return new Settings(NoiseShaders.settingsWords(noise)); }

        private static void ordinal(int[] w, int i, int count, String name) {
            if (w[i] < 0 || w[i] >= count) throw new IllegalArgumentException(name + " ordinal out of range: " + w[i]);
        }

        @Override public int[] words() { return words.clone(); }
        public int seed() { return words[0]; }
        public float frequency() { return Float.intBitsToFloat(words[1]); }
        public FastNoiseLite.NoiseType noiseType() { return FastNoiseLite.NoiseType.values()[words[2]]; }
        public FastNoiseLite.RotationType3D rotationType3D() { return FastNoiseLite.RotationType3D.values()[words[3]]; }
        public FastNoiseLite.FractalType fractalType() { return FastNoiseLite.FractalType.values()[words[4]]; }
        public int octaves() { return words[5]; }
        public float lacunarity() { return Float.intBitsToFloat(words[6]); }
        public float gain() { return Float.intBitsToFloat(words[7]); }
        public float weightedStrength() { return Float.intBitsToFloat(words[8]); }
        public float pingPongStrength() { return Float.intBitsToFloat(words[9]); }
        public FastNoiseLite.CellularDistanceFunction cellularDistanceFunction() { return FastNoiseLite.CellularDistanceFunction.values()[words[10]]; }
        public FastNoiseLite.CellularReturnType cellularReturnType() { return FastNoiseLite.CellularReturnType.values()[words[11]]; }
        public float cellularJitter() { return Float.intBitsToFloat(words[12]); }
        public FastNoiseLite.DomainWarpType domainWarpType() { return FastNoiseLite.DomainWarpType.values()[words[13]]; }
        public float domainWarpAmp() { return Float.intBitsToFloat(words[14]); }

        /** Whether the fractal type is one of the noise fractals (FBm, Ridged, PingPong, Billow, HybridMulti). */
        public boolean noiseFractal() {
            return switch (fractalType()) {
                case FBm, Ridged, PingPong, Billow, HybridMulti -> true;
                default -> false;
            };
        }

        /** A facade with these settings (for CPU comparisons). */
        public FastNoiseLite toFastNoiseLite() {
            FastNoiseLite n = new FastNoiseLite(seed());
            n.SetFrequency(frequency());
            n.SetNoiseType(noiseType());
            n.SetRotationType3D(rotationType3D());
            n.SetFractalType(fractalType());
            n.SetFractalOctaves(octaves());
            n.SetFractalLacunarity(lacunarity());
            n.SetFractalGain(gain());
            n.SetFractalWeightedStrength(weightedStrength());
            n.SetFractalPingPongStrength(pingPongStrength());
            n.SetCellularDistanceFunction(cellularDistanceFunction());
            n.SetCellularReturnType(cellularReturnType());
            n.SetCellularJitter(cellularJitter());
            n.SetDomainWarpType(domainWarpType());
            n.SetDomainWarpAmp(domainWarpAmp());
            return n;
        }

        @Override public boolean equals(Object o) { return o instanceof Settings s && Arrays.equals(words, s.words); }
        @Override public int hashCode() { return Arrays.hashCode(words); }
        @Override public String toString() {
            return noiseType() + "/" + fractalType() + "/" + rotationType3D() + " seed " + seed() + " f " + frequency()
                    + " oct " + octaves() + " lac " + lacunarity() + " gain " + gain()
                    + (noiseType() == FastNoiseLite.NoiseType.Cellular ? " " + cellularDistanceFunction() + "/" + cellularReturnType() + " jitter " + cellularJitter() : "")
                    + (weightedStrength() != 0 ? " ws " + weightedStrength() : "");
        }
    }

    /** A row-major 2D grid: point {@code (x, y)} is at {@code (originX + x stepX, originY + y stepY)}, in float. */
    public record Grid2D(int width, int height, float originX, float originY, float stepX, float stepY) {
        public Grid2D {
            dimension(width, "width"); dimension(height, "height");
            finite(originX, "originX"); finite(originY, "originY"); finite(stepX, "stepX"); finite(stepY, "stepY");
            if ((long) width * height > Checks.MAX_INDEX + 1) throw new IllegalArgumentException("grid larger than 2^32 elements");
        }
        /** The number of grid points. */
        public long count() { return (long) width * height; }
        float x(int i) { return originX + (float) i * stepX; }
        float y(int j) { return originY + (float) j * stepY; }
        double maxAbs() { return Math.max(Math.max(Math.abs(x(0)), Math.abs(x(width - 1))), Math.max(Math.abs(y(0)), Math.abs(y(height - 1)))); }
    }

    /** A 3D grid, x fastest: point {@code (x, y, z)} is at {@code origin + index * step} per axis, in float. */
    public record Grid3D(int width, int height, int depth, float originX, float originY, float originZ,
            float stepX, float stepY, float stepZ) {
        public Grid3D {
            dimension(width, "width"); dimension(height, "height"); dimension(depth, "depth");
            finite(originX, "originX"); finite(originY, "originY"); finite(originZ, "originZ");
            finite(stepX, "stepX"); finite(stepY, "stepY"); finite(stepZ, "stepZ");
            if ((long) width * height > (Checks.MAX_INDEX + 1) / depth) throw new IllegalArgumentException("grid larger than 2^32 elements");
        }
        /** A cube of {@code n^3} points with unit spacing from {@code origin}. */
        public static Grid3D cube(int n, float originX, float originY, float originZ) {
            return new Grid3D(n, n, n, originX, originY, originZ, 1, 1, 1);
        }
        /** The number of grid points. */
        public long count() { return (long) width * height * depth; }
        float x(int i) { return originX + (float) i * stepX; }
        float y(int j) { return originY + (float) j * stepY; }
        float z(int k) { return originZ + (float) k * stepZ; }
        double maxAbs() {
            return Math.max(Math.max(Math.max(Math.abs(x(0)), Math.abs(x(width - 1))), Math.max(Math.abs(y(0)), Math.abs(y(height - 1)))),
                    Math.max(Math.abs(z(0)), Math.abs(z(depth - 1))));
        }
    }

    private static void dimension(int n, String name) {
        if (n < 1 || n > MAX_DIMENSION) throw new IllegalArgumentException(name + " must be in [1, 2^24]: " + n);
    }

    private static void finite(float v, String name) {
        if (!Float.isFinite(v)) throw new IllegalArgumentException(name + " must be finite: " + v);
    }

    private final GpuDevice device;
    private final Settings noise;
    private final Settings warp;          // null for a plain instance
    private final Map<String, GpuComputePipeline> pipelines = new HashMap<>();
    private final NoiseReadback readback;
    private boolean closed;

    private GpuNoise(GpuDevice device, Settings noise, Settings warp) {
        this.device = Checks.notNull(device, "device");
        this.noise = Checks.notNull(noise, "settings");
        this.warp = warp;
        readback = new NoiseReadback(device);
        for (String k : warp == null ? List.of(GRID_2D, GRID_3D) : List.of(WARP_2D, WARP_3D)) {
            int bytes = KERNELS.parameterBytes(k);
            if (bytes > device.capabilities().maxParameterBytes()) {
                throw new ComputeException(ComputeException.Code.UNSUPPORTED, k + " needs " + bytes
                        + " parameter bytes; the device accepts " + device.capabilities().maxParameterBytes());
            }
        }
    }

    /** Noise with a snapshot of {@code noise}'s settings. */
    public static GpuNoise create(GpuDevice device, FastNoiseLite noise) { return create(device, Settings.of(noise)); }

    /** Noise with {@code settings}. */
    public static GpuNoise create(GpuDevice device, Settings settings) { return new GpuNoise(device, settings, null); }

    /**
     * Warps each 2D or 3D point before sampling the noise field. The warp has its own seed, frequency,
     * amplitude, algorithm, fractal settings and 3D rotation. Both configurations are captured at creation.
     */
    public static GpuNoise createWarped(GpuDevice device, FastNoiseLite warp, FastNoiseLite noise) {
        return createWarped(device, Settings.of(warp), Settings.of(noise));
    }

    /** Domain-warped 2D and 3D noise from settings (see {@link #createWarped(GpuDevice, FastNoiseLite, FastNoiseLite)}). */
    public static GpuNoise createWarped(GpuDevice device, Settings warp, Settings noise) {
        return new GpuNoise(device, noise, Checks.notNull(warp, "warp"));
    }

    /** The noise settings. */
    public Settings settings() { return noise; }

    /** The warp settings, or null for an instance without domain warp. */
    public Settings warpSettings() { return warp; }

    /** Whether this instance warps each point before sampling. */
    public boolean warped() { return warp != null; }

    /** The device this instance runs on. */
    public GpuDevice device() { return device; }

    /** Precompiles the 2D and 3D grid pipelines. A 4D slice compiles its own pipeline on first use. */
    public GpuNoise prepare() {
        open();
        pipeline(warp == null ? GRID_2D : WARP_2D);
        pipeline(warp == null ? GRID_3D : WARP_3D);
        return this;
    }

    /**
     * Records a fill of {@code grid} into {@code out}, FP32 from element {@code offset} (row-major, {@code width}
     * elements per row): plain 2D noise, or warped noise for a {@link #createWarped warped} instance.
     */
    public GpuCommandEncoder encode2D(GpuCommandEncoder encoder, Grid2D grid, GpuBuffer out, long offset) {
        return encodePlane(encoder, grid, out, offset, warp == null ? GRID_2D : WARP_2D, 1);
    }

    /** Write (value, dx, dy) triples from a plain field in one dispatch. Offset is in floats. */
    public GpuCommandEncoder encodeWithGradient2D(GpuCommandEncoder encoder, Grid2D grid, GpuBuffer out, long offset) {
        requireAnalytic();
        return encodePlane(encoder, grid, out, offset, ANALYTIC_2D, 3);
    }

    private GpuCommandEncoder encodePlane(GpuCommandEncoder encoder, Grid2D grid, GpuBuffer out, long offset,
            String kernel, int components) {
        open();
        Checks.notNull(encoder, "encoder"); Checks.notNull(grid, "grid");
        checkTarget(out, offset, grid.count() * components);
        Dimensions groups = groups(device, grid.width(), grid.height(), 1);
        checkReach(grid.maxAbs());
        var block = settingsBlock(kernel)
                .u32("width", grid.width()).u32("height", grid.height()).u32("offset", offset)
                .f32("originX", grid.originX()).f32("originY", grid.originY())
                .f32("stepX", grid.stepX()).f32("stepY", grid.stepY());
        return encoder.dispatch(pipeline(kernel), Map.of(0, out), block.bytes(), groups, kernel);
    }

    /** Records a fill of {@code grid} into {@code out}, FP32 from element {@code offset} (x fastest, then y, then z). */
    public GpuCommandEncoder encode3D(GpuCommandEncoder encoder, Grid3D grid, GpuBuffer out, long offset) {
        open();
        Checks.notNull(grid, "grid");
        checkReach(grid.maxAbs());
        return encodeVolume(encoder, grid, out, offset, warp == null ? GRID_3D : WARP_3D, 0, 1);
    }

    /** Write (value, dx, dy, dz) records from a plain field in one dispatch. Offset is in floats. */
    public GpuCommandEncoder encodeWithGradient3D(GpuCommandEncoder encoder, Grid3D grid, GpuBuffer out, long offset) {
        requireAnalytic();
        Checks.notNull(grid, "grid");
        checkReach(grid.maxAbs());
        return encodeVolume(encoder, grid, out, offset, ANALYTIC_3D, 0, 4);
    }

    private void requireAnalytic() {
        open();
        if (warped()) throw new IllegalStateException("analytic gradients require a plain GpuNoise.create instance");
        checkGradientScale(noise);
    }

    static void checkGradientScale(Settings settings) {
        if (settings.noiseFractal() && Math.pow(Math.abs(settings.lacunarity()), settings.octaves() - 1) > Float.MAX_VALUE) {
            throw new IllegalArgumentException("analytic gradient octave scale exceeds FP32");
        }
    }

    /**
     * Records a volume of the four-dimensional field at fixed world coordinate {@code w}.
     * Each dispatch may supply a different w. Output is FP32, x fastest, from element {@code offset}.
     * Uses plain noise or noise fractals on an instance returned by {@link #create}.
     */
    public GpuCommandEncoder encode4D(GpuCommandEncoder encoder, Grid3D grid, float w, GpuBuffer out, long offset) {
        checkSlice(grid, w);
        return encodeVolume(encoder, grid, out, offset, SLICE_4D, w, 1);
    }

    private void checkSlice(Grid3D grid, float w) {
        open();
        Checks.notNull(grid, "grid");
        if (warp != null) throw new IllegalStateException("4D slices require a plain GpuNoise.create instance");
        finite(w, "w");
        double reach = Math.max(grid.maxAbs(), Math.abs(w));
        double scale = noise.noiseFractal() ? Math.max(1, Math.pow(Math.abs(noise.lacunarity()), noise.octaves() - 1)) : 1;
        // Each simplex axis adds (x+y+z+w)*(sqrt(5)-1)/4. Other fields use an unskewed lattice.
        boolean simplex = noise.noiseType() == FastNoiseLite.NoiseType.OpenSimplex2
                || noise.noiseType() == FastNoiseLite.NoiseType.OpenSimplex2S;
        double lattice = reach * Math.abs(noise.frequency()) * scale * (simplex ? Math.sqrt(5) : 1);
        if (!(lattice < MAX_LATTICE) || scale > Float.MAX_VALUE) {
            throw new IllegalArgumentException("4D slice exceeds the GPU lattice or octave scale range");
        }
    }

    private GpuCommandEncoder encodeVolume(GpuCommandEncoder encoder, Grid3D grid, GpuBuffer out, long offset,
            String kernel, float w, int components) {
        Checks.notNull(encoder, "encoder");
        checkTarget(out, offset, grid.count() * components);
        Dimensions groups = groups(device, grid.width(), grid.height(), grid.depth());
        var block = settingsBlock(kernel)
                .u32("width", grid.width()).u32("height", grid.height()).u32("offset", offset)
                .f32("originX", grid.originX()).f32("originY", grid.originY()).f32("originZ", grid.originZ())
                .f32("stepX", grid.stepX()).f32("stepY", grid.stepY()).f32("stepZ", grid.stepZ());
        if (warp == null) block.u32("depth", grid.depth());
        else block.i32("warpRotation", warp.words[3]);
        if (kernel.equals(SLICE_4D)) block.f32("w", w);
        return encoder.dispatch(pipeline(kernel), Map.of(0, out), block.bytes(), groups, kernel);
    }

    /** Fills {@code grid} on the GPU, waits, and returns it (row-major). */
    public float[] fill2D(Grid2D grid) {
        float[] dest = new float[Math.toIntExact(grid.count())];
        fill2D(grid, dest, 0);
        return dest;
    }

    /** Fills {@code grid} on the GPU, waits, and copies it into {@code dest} from {@code destOffset}. */
    public void fill2D(Grid2D grid, float[] dest, int destOffset) {
        open();
        readback.fill(grid.count(), dest, destOffset, (e, b) -> encode2D(e, grid, b, 0));
    }

    /** Fills {@code grid} on the GPU, waits, and returns it (x fastest, then y, then z). */
    public float[] fill3D(Grid3D grid) {
        float[] dest = new float[Math.toIntExact(grid.count())];
        fill3D(grid, dest, 0);
        return dest;
    }

    /** Fills {@code grid} on the GPU, waits, and copies it into {@code dest} from {@code destOffset}. */
    public void fill3D(Grid3D grid, float[] dest, int destOffset) {
        open();
        readback.fill(grid.count(), dest, destOffset, (e, b) -> encode3D(e, grid, b, 0));
    }

    /** Return x-fastest records of one value followed by its 2 world-space partial derivatives. */
    public float[] fillWithGradient2D(Grid2D grid) {
        requireAnalytic();
        float[] dest = new float[NoiseReadback.mappedCount(grid.count() * 3)];
        fillWithGradient2D(grid, dest, 0);
        return dest;
    }

    /** Copy the packed records into a reusable array starting at a float offset. */
    public void fillWithGradient2D(Grid2D grid, float[] dest, int destOffset) {
        requireAnalytic();
        readback.fill(NoiseReadback.mappedCount(grid.count() * 3), dest, destOffset,
                (e, b) -> encodeWithGradient2D(e, grid, b, 0));
    }

    /** Return x-fastest records of one value followed by its 3 world-space partial derivatives. */
    public float[] fillWithGradient3D(Grid3D grid) {
        requireAnalytic();
        float[] dest = new float[NoiseReadback.mappedCount(grid.count() * 4)];
        fillWithGradient3D(grid, dest, 0);
        return dest;
    }

    /** Copy the packed records into a reusable array starting at a float offset. */
    public void fillWithGradient3D(Grid3D grid, float[] dest, int destOffset) {
        requireAnalytic();
        readback.fill(NoiseReadback.mappedCount(grid.count() * 4), dest, destOffset,
                (e, b) -> encodeWithGradient3D(e, grid, b, 0));
    }

    /** Samples the four-dimensional field at fixed {@code w} and returns one x-fastest volume. */
    public float[] fill4D(Grid3D grid, float w) {
        checkSlice(grid, w);
        float[] dest = new float[Math.toIntExact(grid.count())];
        readSlice(grid, w, dest, 0);
        return dest;
    }

    /** Samples one animation frame into a caller-owned array beginning at {@code destOffset}. */
    public void fill4D(Grid3D grid, float w, float[] dest, int destOffset) {
        checkSlice(grid, w);
        readSlice(grid, w, dest, destOffset);
    }

    private void readSlice(Grid3D grid, float w, float[] dest, int destOffset) {
        readback.fill(grid.count(), dest, destOffset, (e, b) -> encodeVolume(e, grid, b, 0, SLICE_4D, w, 1));
    }

    private void checkTarget(GpuBuffer out, long offset, long count) {
        Checks.notNull(out, "out");
        Checks.nonNegative(offset, "offset");
        if (offset > Checks.MAX_INDEX - (count - 1)) throw new IllegalArgumentException("offset + grid exceeds 32-bit indices: " + offset + " + " + count);
        Checks.range(out, offset, count, 4, "output");
    }

    static Dimensions groups(GpuDevice device, int width, int height, int depth) {
        GpuCapabilities caps = device.capabilities();
        int gx = Math.ceilDiv(width, GROUP);
        Dimensions max = caps.maxGroupCount();
        if (gx > max.x() || height > max.y() || depth > max.z()) {
            throw new IllegalArgumentException("grid " + width + "x" + height + "x" + depth + " needs " + gx + "x" + height + "x" + depth
                    + " groups; the device allows " + max);
        }
        return new Dimensions(gx, height, depth);
    }

    private void checkReach(double reach) {
        if (warp != null) {
            double warpedReach = reach + 4.0 * Math.abs(warp.domainWarpAmp()) * warp.octaves();
            boolean progressive = warp.fractalType() == FastNoiseLite.FractalType.DomainWarpProgressive && warp.octaves() > 1;
            checkLattice(warp, progressive ? warpedReach : reach, "warp");
            reach = warpedReach;
        }
        checkLattice(noise, reach, "noise");
    }

    /** Rejects grids whose lattice coordinates would overflow the GPU's 32-bit cells. */
    static void checkLattice(Settings s, double maxAbs, String what) {
        double scale = 1;
        if (s.noiseFractal() || s.fractalType() == FastNoiseLite.FractalType.DomainWarpProgressive
                || s.fractalType() == FastNoiseLite.FractalType.DomainWarpIndependent) {
            scale = Math.max(1, Math.pow(Math.abs(s.lacunarity()), s.octaves() - 1));
        }
        double lattice = 2 * maxAbs * Math.abs(s.frequency()) * scale;   // 2: the skew and rotations grow a coordinate
        if (!(lattice < MAX_LATTICE)) {
            throw new IllegalArgumentException(what + " lattice coordinates reach " + lattice + " (|coordinate| " + maxAbs
                    + ", frequency " + s.frequency() + ", octave scale " + scale + "); the GPU needs them below 2^30");
        }
    }

    private ParameterLayout.Block settingsBlock(String kernel) {
        var block = ParameterLayout.of(KERNELS, kernel).block();
        int[] w = noise.words;
        // The compact 3D warp ABI ends the sampled field at cellularJitter.
        int wordCount = kernel.equals(WARP_3D) ? 13 : w.length;
        for (int i = 0; i < wordCount; i++) {
            String f = SETTING_FIELDS[i];
            switch (i) {
                case 1, 6, 7, 8, 9, 12, 14 -> block.f32(f, Float.intBitsToFloat(w[i]));
                case 15 -> block.i32(f, 0);
                default -> block.i32(f, w[i]);
            }
        }
        if (warp != null) {
            block.i32("warpSeed", warp.seed()).f32("warpFrequency", warp.frequency())
                    .i32("warpFractalType", warp.words[4]).i32("warpOctaves", warp.octaves())
                    .f32("warpLacunarity", warp.lacunarity()).f32("warpGain", warp.gain())
                    .i32("warpType", warp.words[13]).f32("warpAmp", warp.domainWarpAmp());
        }
        return block;
    }

    private GpuComputePipeline pipeline(String kernel) {
        GpuComputePipeline p = pipelines.get(kernel);
        if (p != null) return p;
        Map<String, Object> constants = new HashMap<>();
        if (specialize) {
            constants.put("NOISE_TYPE", noise.words[2]);
            constants.put("FRACTAL_TYPE", noise.words[4]);
            if (warp != null) {
                constants.put("WARP_FRACTAL_TYPE", warp.words[4]);
                constants.put("WARP_TYPE", warp.words[13]);
            }
        }
        p = device.pipeline(KERNELS.pipeline(kernel, List.of(Access.WRITE), Set.of(GpuCapabilities.FP32, GpuCapabilities.INT32), Set.of(), constants));
        pipelines.put(kernel, p);
        return p;
    }

    private void open() { if (closed) throw new IllegalStateException("GpuNoise is closed"); }

    /**
     * The largest difference allowed between the 2D and 3D grid kernels and {@link GpuNoiseReference} for a result
     * {@code v}: {@code 2^-100} for subnormals the device flushes, plus {@code (8 + 4 octaves) 2^-24 (1 + |v|)} where
     * the configuration evaluates a device division or square root (fractal bounding, domain warp, Euclidean cellular
     * distances, {@code Distance2Div}); octaves counts the noise's and the warp's.
     *
     * @param noise the noise settings
     * @param warp the warp settings, or null
     * @param v the reference value
     */
    public static double tolerance(Settings noise, Settings warp, double v) {
        int octaves = 0;
        boolean device = false;
        if (noise.noiseFractal()) { device = true; octaves += noise.octaves(); }
        if (noise.noiseType() == FastNoiseLite.NoiseType.Cellular
                && (noise.cellularDistanceFunction() == FastNoiseLite.CellularDistanceFunction.Euclidean
                    || noise.cellularReturnType() == FastNoiseLite.CellularReturnType.Distance2Div)) device = true;
        if (warp != null) { device = true; octaves += warp.octaves(); }
        return 0x1p-100 + (device ? (8 + 4 * octaves) * 0x1p-24 * (1 + Math.abs(v)) : 0);
    }

    /** The accuracy contract (see the class description). */
    public static AccuracyContract contract() {
        return new AccuracyContract("GpuNoise: FastNoiseLite plain and domain-warped 2D and 3D grids", List.of("FP32 settings and grid"),
                "none", "FP32", AccuracyContract.Order.FIXED,
                AccuracyContract.Bound.formula("|v - GpuNoiseReference| <= 2^-100 + k (8 + 4 octaves) 2^-24 (1 + |v|), k = 1 where a "
                        + "device division or sqrt is evaluated (fractals, warp, Euclidean cellular, Distance2Div), else 0; "
                        + "against the facade's double pipeline the difference is the float coordinate rounding times the field's slope"),
                "GpuNoiseReference");
    }

    @Override public void close() {
        if (closed) return;
        closed = true;
        for (var p : pipelines.values()) p.close();
        pipelines.clear();
        readback.close();
    }
}
