package org.dynamisengine.gpu.noise;

import static org.junit.jupiter.api.Assertions.*;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import com.cognitivedynamics.noisegen.FastNoiseLite.CellularDistanceFunction;
import com.cognitivedynamics.noisegen.FastNoiseLite.CellularReturnType;
import com.cognitivedynamics.noisegen.FastNoiseLite.DomainWarpType;
import com.cognitivedynamics.noisegen.FastNoiseLite.FractalType;
import com.cognitivedynamics.noisegen.FastNoiseLite.NoiseType;
import com.cognitivedynamics.noisegen.FastNoiseLite.RotationType3D;
import com.cognitivedynamics.noisegen.NoiseSettings;
import com.cognitivedynamics.noisegen.NoiseTypes;
import com.cognitivedynamics.noisegen.derivatives.NoiseDerivatives;
import com.cognitivedynamics.noisegen.graph.NoiseGraph;
import com.cognitivedynamics.noisegen.graph.NoiseNode;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.EnumSet;
import java.util.concurrent.ForkJoinPool;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.noise.GpuNoise.Grid2D;
import org.dynamisengine.gpu.noise.GpuNoise.Grid3D;
import org.dynamisengine.gpu.noise.GpuNoise.Settings;
import org.dynamisengine.gpu.noise.GpuWorldNoise.Axis;
import org.junit.jupiter.api.*;

/**
 * GpuNoise on a real device. Every element is checked twice:
 * <ul>
 * <li>against {@link GpuNoiseReference} (the float coordinate pipeline on the CPU, around the facade's own
 * generators) within {@link GpuNoise#tolerance}: 2^-100 for flushed subnormals, plus a few ulps where a device
 * division or square root is evaluated;</li>
 * <li>against the Java facade ({@code fillGrid2D/3D}, {@code DomainWarp} then {@code GetNoise}), within the
 * difference the float coordinate pipeline itself makes plus that tolerance: {@code |gpu - facade| <= |reference -
 * facade| + tolerance}. The largest {@code |gpu - facade|} per coordinate band is reported.</li>
 * </ul>
 * Elements outside the grid must keep their sentinel. The worst error / tolerance is printed per test.
 */
abstract class GpuNoiseConformance {
    protected abstract GpuProvider provider();
    protected GpuDevice device;
    static final Duration WAIT = Duration.ofSeconds(120);
    static final float SENTINEL = -7.25f;

    /** Per-test statistics. */
    double worstRatio;
    long elements, inexact, signedZeros;
    double worstFacade;
    String worstFacadeAt = "";
    long slicePoints;
    double worstSliceError;

    @BeforeEach void open() {
        var adapter = provider().adapters().getFirst();
        device = adapter.open();
        worstRatio = 0; elements = 0; inexact = 0; signedZeros = 0; worstFacade = 0;
    }

    @AfterEach void close(TestInfo info) {
        if (elements > 0) {
            System.out.printf("%s %s: %d elements, %d not bit-exact (%d more differ only in the sign of zero), worst error/tolerance %.3g, worst |gpu - facade| %.3g %s%n",
                    device.adapter().backend(), info.getDisplayName(), elements, inexact, signedZeros, worstRatio, worstFacade, worstFacadeAt);
        }
        if (slicePoints > 0) {
            System.out.printf("%s %s: %d 4D samples, max |gpu - fillGrid4D| %.3g%n",
                    device.adapter().backend(), info.getDisplayName(), slicePoints, worstSliceError);
        }
        device.close();
    }

    GpuBuffer buffer(long floats) {
        return device.allocate(new BufferDescriptor(4 * floats, EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE,
                BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
    }

    interface Encode { void into(GpuCommandEncoder e, GpuBuffer b, long offset); }

    /** Runs one fill at {@code offset} inside a sentinel-filled buffer with {@code tail} spare floats; checks the margins. */
    float[] run(long count, long offset, int tail, Encode encode) {
        long total = offset + count + tail;
        ByteBuffer got;
        try (var b = buffer(total); var e = device.encoder()) {
            e.fill(b, Float.floatToRawIntBits(SENTINEL));
            encode.into(e, b, offset);
            var read = e.download(b);
            try (var sub = device.queue().submit(e)) { assertTrue(sub.await(WAIT), "timeout"); }
            got = ByteBuffer.wrap(read.bytes()).order(ByteOrder.LITTLE_ENDIAN);
        }
        for (long i = 0; i < total; i++) {
            if (i == offset) { i += count - 1; continue; }
            assertEquals(SENTINEL, got.getFloat((int) (4 * i)), "element " + i + " outside the grid was written");
        }
        float[] out = new float[(int) count];
        got.position((int) (4 * offset));
        got.asFloatBuffer().get(out);
        return out;
    }

    void compare(String what, Settings noise, Settings warp, float[] gpu, float[] ref, float[] facade) {
        for (int i = 0; i < gpu.length; i++) {
            double tol = GpuNoise.tolerance(noise, warp, ref[i]);
            double err = Math.abs((double) gpu[i] - ref[i]);
            if (Float.floatToRawIntBits(gpu[i]) != Float.floatToRawIntBits(ref[i])) {
                if (gpu[i] == ref[i]) { if (signedZeros++ == 0) System.out.println("signed zero: gpu " + gpu[i] + ", reference " + ref[i] + " in " + what); }
                else inexact++;
            }
            if (!(err <= tol)) fail(what + " element " + i + ": gpu " + gpu[i] + ", reference " + ref[i] + ", tolerance " + tol);
            worstRatio = Math.max(worstRatio, err / tol);
            if (facade != null) {
                double fd = Math.abs((double) gpu[i] - facade[i]);
                double allowed = Math.abs((double) ref[i] - facade[i]) + tol;
                assertTrue(fd <= allowed, what + " element " + i + ": gpu " + gpu[i] + ", facade " + facade[i] + ", allowed " + allowed);
                if (fd > worstFacade) {
                    worstFacade = fd;
                    worstFacadeAt = "(" + what + " element " + i + ": gpu " + gpu[i] + ", reference " + ref[i] + ", facade " + facade[i] + ")";
                }
            }
        }
        elements += gpu.length;
    }

    static float[] facade2D(Settings s, Grid2D g) {
        float[] f = new float[(int) g.count()];
        s.toFastNoiseLite().fillGrid2D(s.seed(), f, 0, g.width(), g.height(), g.originX(), g.originY(), g.stepX(), g.stepY(), ForkJoinPool.commonPool());
        return f;
    }

    static float[] facade3D(Settings s, Grid3D g) {
        float[] f = new float[(int) g.count()];
        s.toFastNoiseLite().fillGrid3D(s.seed(), f, 0, g.width(), g.height(), g.depth(), g.originX(), g.originY(), g.originZ(),
                g.stepX(), g.stepY(), g.stepZ(), ForkJoinPool.commonPool());
        return f;
    }

    /** The facade's warp-then-sample: DomainWarp(Vector2) of the world point, then GetNoise there. */
    static float[] facadeWarped(Settings warp, Settings noise, Grid2D g) {
        var w = warp.toFastNoiseLite(); var n = noise.toFastNoiseLite();
        float[] f = new float[(int) g.count()];
        for (int j = 0, k = 0; j < g.height(); j++) for (int i = 0; i < g.width(); i++) {
            var v = new FastNoiseLite.Vector2((float) (g.originX() + (double) i * g.stepX()), (float) (g.originY() + (double) j * g.stepY()));
            w.DomainWarp(v);
            f[k++] = n.GetNoise(v.x, v.y);
        }
        return f;
    }

    void check2D(Settings s, Grid2D g, long offset) {
        try (var gpu = GpuNoise.create(device, s)) {
            float[] got = run(g.count(), offset, 37, (e, b, off) -> gpu.encode2D(e, g, b, off));
            compare("2D " + s + " " + g, s, null, got, GpuNoiseReference.fill2D(s, g), facade2D(s, g));
        }
    }

    void check3D(Settings s, Grid3D g, long offset) {
        try (var gpu = GpuNoise.create(device, s)) {
            float[] got = run(g.count(), offset, 37, (e, b, off) -> gpu.encode3D(e, g, b, off));
            compare("3D " + s + " " + g, s, null, got, GpuNoiseReference.fill3D(s, g), facade3D(s, g));
        }
    }

    void checkWarped(Settings warp, Settings s, Grid2D g, long offset) {
        try (var gpu = GpuNoise.createWarped(device, warp, s)) {
            float[] got = run(g.count(), offset, 37, (e, b, off) -> gpu.encode2D(e, g, b, off));
            compare("warp " + warp.domainWarpType() + "/" + warp.fractalType() + " then " + s, s, warp, got,
                    GpuNoiseReference.fillWarped2D(warp, s, g), facadeWarped(warp, s, g));
        }
    }

    void checkWarped(Settings warp, Settings noise, Grid3D grid, long offset) {
        var w = warp.toFastNoiseLite();
        var n = noise.toFastNoiseLite();
        var point = new FastNoiseLite.Vector3(0, 0, 0);
        float[] facade = new float[(int) grid.count()];
        int index = 0;
        for (int z = 0; z < grid.depth(); z++) {
            for (int y = 0; y < grid.height(); y++) {
                for (int x = 0; x < grid.width(); x++) {
                    point.x = grid.x(x);
                    point.y = grid.y(y);
                    point.z = grid.z(z);
                    w.DomainWarp(point);
                    facade[index++] = n.GetNoise(point.x, point.y, point.z);
                }
            }
        }
        try (var gpu = GpuNoise.createWarped(device, warp, noise)) {
            float[] got = run(grid.count(), offset, 37, (e, b, off) -> gpu.encode3D(e, grid, b, off));
            compare("warp3D " + warp.domainWarpType() + "/" + warp.fractalType() + "/" + warp.rotationType3D(),
                    noise, warp, got, GpuNoiseReference.fillWarped3D(warp, noise, grid), facade);
        }
    }

    static FastNoiseLite base(NoiseType type, FractalType fractal, RotationType3D rotation, boolean varied) {
        var n = new FastNoiseLite(varied ? -90210 : 1337);
        n.SetNoiseType(type); n.SetFractalType(fractal); n.SetRotationType3D(rotation);
        if (varied) {
            n.SetFrequency(0.0231f); n.SetFractalOctaves(5); n.SetFractalLacunarity(1.87f); n.SetFractalGain(0.6f);
            n.SetFractalWeightedStrength(0.35f); n.SetFractalPingPongStrength(2.5f);
            n.SetCellularDistanceFunction(CellularDistanceFunction.Euclidean); n.SetCellularReturnType(CellularReturnType.Distance2Sub);
        } else {
            n.SetFrequency(0.0137f); n.SetFractalOctaves(4);
        }
        return n;
    }

    static final Grid2D GRID_2D = new Grid2D(67, 19, -431.7f, 288.3f, 13.1f, 17.9f);
    static final Grid3D GRID_3D = new Grid3D(37, 9, 5, 512.5f, -333.3f, 97.1f, 11.3f, 19.7f, 23.9f);

    @Test void everyNoiseTypeFractalTypeAndRotation() {
        for (NoiseType type : NoiseType.values()) {
            for (FractalType fractal : FractalType.values()) {
                for (RotationType3D rotation : RotationType3D.values()) {
                    var s = Settings.of(base(type, fractal, rotation, false));
                    if (rotation == RotationType3D.None) check2D(s, GRID_2D, 5);   // 2D ignores the rotation
                    check3D(s, GRID_3D, 3);
                }
                var varied = Settings.of(base(type, fractal, RotationType3D.ImproveXZPlanes, true));
                check2D(varied, GRID_2D, 0);
                check3D(varied, GRID_3D, 0);
            }
        }
    }

    @Test void cellularSweep() {
        for (CellularDistanceFunction df : CellularDistanceFunction.values()) {
            for (CellularReturnType rt : CellularReturnType.values()) {
                for (float jitter : new float[] {1f, 0.45f}) {
                    var n = base(NoiseType.Cellular, FractalType.None, RotationType3D.None, false);
                    n.SetCellularDistanceFunction(df); n.SetCellularReturnType(rt); n.SetCellularJitter(jitter); n.SetFrequency(0.031f);
                    var s = Settings.of(n);
                    check2D(s, GRID_2D, 1);
                    check3D(s, GRID_3D, 1);
                }
            }
        }
    }

    @Test void warpModes() {
        NoiseType[] targets = {NoiseType.OpenSimplex2, NoiseType.Cellular, NoiseType.Perlin};
        FractalType[] targetFractals = {FractalType.FBm, FractalType.None, FractalType.Ridged};
        var g = new Grid2D(70, 33, -611.1f, 405.4f, 9.7f, 13.3f);
        for (DomainWarpType type : DomainWarpType.values()) {
            for (FractalType mode : new FractalType[] {FractalType.None, FractalType.DomainWarpProgressive, FractalType.DomainWarpIndependent}) {
                for (int t = 0; t < targets.length; t++) {
                    var w = new FastNoiseLite(31 + t);
                    w.SetDomainWarpType(type); w.SetFractalType(mode); w.SetDomainWarpAmp(35f + 10 * t); w.SetFrequency(0.009f + 0.004f * t);
                    w.SetFractalOctaves(3 + t); w.SetFractalLacunarity(t == 1 ? 2.2f : 2f); w.SetFractalGain(0.5f + 0.05f * t);
                    var n = base(targets[t], targetFractals[t], RotationType3D.None, false);
                    if (targets[t] == NoiseType.Cellular) n.SetCellularReturnType(CellularReturnType.CellValue);
                    checkWarped(Settings.of(w), Settings.of(n), g, t);
                    w.SetRotationType3D(RotationType3D.values()[t]);
                    n.SetRotationType3D(RotationType3D.values()[(t + 1) % 3]);
                    checkWarped(Settings.of(w), Settings.of(n),
                            new Grid3D(65, 7, 4, -121.3f, 87.2f, -9.7f, 3.4f, -7.1f, 6.2f), 5 + t);
                }
            }
        }
    }

    @Test void partialFinalWorkgroups() {
        var s = Settings.of(base(NoiseType.OpenSimplex2S, FractalType.Billow, RotationType3D.None, false));
        for (int width : new int[] {1, 2, 63, 64, 65, 127, 128, 129, 200}) {
            for (int height : new int[] {1, 3}) check2D(s, new Grid2D(width, height, 10.5f, -3.25f, 1.7f, 2.3f), width % 7);
            check3D(s, new Grid3D(width, 2, 3, 10.5f, -3.25f, 4f, 1.7f, 2.3f, 3.1f), width % 5);
        }
        var w = new FastNoiseLite(9); w.SetFractalType(FractalType.DomainWarpProgressive); w.SetDomainWarpAmp(20f);
        for (int width : new int[] {1, 63, 65, 129}) checkWarped(Settings.of(w), s, new Grid2D(width, 2, 0.5f, 0.5f, 3f, 3f), 11);
    }

    @Test void largeGrids() {
        var fbm = Settings.of(base(NoiseType.OpenSimplex2, FractalType.FBm, RotationType3D.None, false));
        check2D(fbm, new Grid2D(2048, 2048, -1024f, -1024f, 1f, 1f), 1000);
        var perlin = Settings.of(base(NoiseType.Perlin, FractalType.Ridged, RotationType3D.ImproveXYPlanes, false));
        check3D(perlin, Grid3D.cube(128, -64f, -64f, -64f), 77);
        var w = new FastNoiseLite(3); w.SetDomainWarpAmp(30f);
        checkWarped(Settings.of(w), fbm, new Grid2D(1024, 1024, -512f, -512f, 1f, 1f), 0);
    }

    /** The facade difference grows with |coordinate * frequency|; reported per band and noise type. */
    @Test void facadeDifferenceByCoordinateBand() {
        for (double band : new double[] {1e3, 1e4}) {
            for (NoiseType type : NoiseType.values()) {
                double before = worstFacade; String beforeAt = worstFacadeAt; worstFacade = 0;
                for (FractalType fractal : new FractalType[] {FractalType.None, FractalType.FBm, FractalType.Ridged, FractalType.PingPong}) {
                    var s = Settings.of(base(type, fractal, RotationType3D.None, true));
                    float step = (float) (2 * band / 99);
                    check2D(s, new Grid2D(100, 100, (float) -band, (float) -band, step, step), 0);
                    check3D(s, new Grid3D(22, 22, 22, (float) -band, (float) -band, (float) -band, step * 4.5f, step * 4.5f, step * 4.5f), 0);
                }
                System.out.printf("%s band |x| <= %.0e, %s: max |gpu - facade| %.3g %s%n", device.adapter().backend(), band, type, worstFacade, worstFacadeAt);
                if (before >= worstFacade) { worstFacade = before; worstFacadeAt = beforeAt; }
            }
        }
    }

    @Test void readBackConvenienceEqualsTheDeviceBuffer() {
        var s = Settings.of(base(NoiseType.Value, FractalType.HybridMulti, RotationType3D.None, false));
        var g2 = new Grid2D(300, 7, 1f, 2f, 0.5f, 0.25f);
        var g3 = new Grid3D(65, 4, 3, 1f, 2f, 3f, 0.5f, 0.25f, 2f);
        try (var gpu = GpuNoise.create(device, s)) {
            float[] small = gpu.fill2D(new Grid2D(5, 1, 0, 0, 1, 1));   // then a larger fill regrows the read-back buffer
            assertEquals(5, small.length);
            float[] dest = new float[(int) g2.count() + 9];
            dest[0] = 42f; dest[dest.length - 1] = 43f;
            gpu.fill2D(g2, dest, 4);
            assertEquals(42f, dest[0]); assertEquals(43f, dest[dest.length - 1]);
            float[] viaBuffer = run(g2.count(), 0, 1, (e, b, off) -> gpu.encode2D(e, g2, b, off));
            for (int i = 0; i < viaBuffer.length; i++) assertEquals(Float.floatToRawIntBits(viaBuffer[i]), Float.floatToRawIntBits(dest[4 + i]), "2D " + i);
            compare("fill2D", s, null, java.util.Arrays.copyOfRange(dest, 4, 4 + viaBuffer.length), GpuNoiseReference.fill2D(s, g2), null);
            float[] three = gpu.fill3D(g3);
            compare("fill3D", s, null, three, GpuNoiseReference.fill3D(s, g3), facade3D(s, g3));
            assertThrows(IllegalArgumentException.class, () -> gpu.fill2D(g2, new float[10], 0));
        }
    }

    // Binary spacings isolate lattice, hash, normalization and interpolation errors from the
    // facade's double world coordinates. Simplex also applies an irrational skew on every octave.
    static final Grid3D SLICE = new Grid3D(67, 3, 2, -7.5f, 2.25f, -1.5f, 0.25f, -0.5f, 0.75f);

    private void compareSlice(FastNoiseLite n, Grid3D g, float w, float[] actual, float tolerance) {
        float[] expected = new float[(int) g.count()];
        n.fillGrid4D(expected, 0, g.width(), g.height(), g.depth(), g.originX(), g.originY(), g.originZ(),
                w, g.stepX(), g.stepY(), g.stepZ());
        String label = "4D " + Settings.of(n) + " w=" + w;
        for (int i = 0; i < actual.length; i++) {
            double error = Math.abs(actual[i] - expected[i]);
            assertEquals(expected[i], actual[i], tolerance, label + " index=" + i);
            worstSliceError = Math.max(worstSliceError, error);
            slicePoints++;
        }
    }

    @Test void sliceMatchesJavaForEverySourceAndFractal() {
        for (var type : NoiseType.values()) {
            for (var fractal : FractalType.values()) {
                var n = base(type, fractal, RotationType3D.ImproveXZPlanes, true);
                n.SetFrequency(0.25f);
                n.SetFractalLacunarity(1.5f);
                n.SetSeed(Integer.MAX_VALUE);  // octave seed wraps
                try (var gpu = GpuNoise.create(device, n)) {
                    float w = -2.375f;
                    var output = run(SLICE.count(), 5, 9, (e, b, off) -> gpu.encode4D(e, SLICE, w, b, off));
                    boolean simplex = type == NoiseType.OpenSimplex2 || type == NoiseType.OpenSimplex2S;
                    compareSlice(n, SLICE, w, output, simplex ? 1e-5f : 2e-6f);
                }
            }
        }
    }

    @Test void sliceMatchesAllCellularModesIncludingTies() {
        var grid = new Grid3D(13, 5, 3, -2.5f, 1.5f, 0, 0.5f, -0.25f, 0.5f);
        for (var distance : CellularDistanceFunction.values()) for (var result : CellularReturnType.values()) {
            var n = new FastNoiseLite(-13);
            n.SetNoiseType(NoiseType.Cellular);
            n.SetFrequency(1);
            n.SetCellularDistanceFunction(distance);
            n.SetCellularReturnType(result);
            for (float jitter : new float[]{0f, 0.75f}) {
                n.SetCellularJitter(jitter);
                try (var gpu = GpuNoise.create(device, n)) {
                    compareSlice(n, grid, -0.5f, gpu.fill4D(grid, -0.5f), 1e-6f);
                }
            }
        }
    }

    @Test void analyticSourcesFractalsRotationsAndLargeOrigins() {
        for (NoiseType source : NoiseType.values()) for (FractalType fractal : FractalType.values()) {
            for (RotationType3D rotation : RotationType3D.values()) {
                var n = base(source, fractal, rotation, true);
                n.SetFrequency(-0.0625f);
                n.SetFractalLacunarity(rotation == RotationType3D.ImproveXZPlanes ? -1.875f : 2);
                checkAnalytic(n, rotation == RotationType3D.None, false);
            }
        }
    }

    @Test void analyticCellularTiesAndFolds() {
        for (var metric : CellularDistanceFunction.values()) for (var mode : CellularReturnType.values()) {
            for (float jitter : new float[]{0, 0.8125f}) {
                var n = base(NoiseType.Cellular, FractalType.None, RotationType3D.None, false);
                n.SetFrequency(1); n.SetCellularDistanceFunction(metric); n.SetCellularReturnType(mode);
                n.SetCellularJitter(jitter);
                checkAnalytic(n, true, true);
            }
        }
        for (FractalType fractal : FractalType.values()) {
            var n = base(NoiseType.Perlin, fractal, RotationType3D.None, true);
            n.SetFrequency(0);
            checkAnalytic(n, true, true);
            n.SetFrequency(1);
            checkAnalytic(n, true, true);
        }
    }

    private void checkAnalytic(FastNoiseLite n, boolean testPlane, boolean ties) {
        // Ordinary coordinates are exactly representable. Prepared windows additionally exercise split and packed cells.
        int seed = Integer.MAX_VALUE;
        n.SetSeed(seed);
        Axis x = ties ? new Axis(-1.5, 0.5) : new Axis(-1.1875, 0.078125);
        Axis y = ties ? new Axis(0, 0) : new Axis(1.71875, -0.34375);
        Axis z = ties ? new Axis(0.5, -0.5) : new Axis(-0.34375, 0.6875);
        int w = 11, h = 3, d = 2;
        var ref = NoiseDerivatives.snapshot(n);
        try (var gpu = GpuNoise.create(device, n)) {
            if (testPlane) {
                var tile = new Grid2D(w, h, (float) x.origin(), (float) y.origin(), (float) x.step(), (float) y.step());
                float[] data = run(3 * tile.count(), 5, 3, (e, b, o) -> gpu.encodeWithGradient2D(e, tile, b, o));
                analyticRecords(n, ref, data, gpu.fill2D(tile), x, y, null, w, h, 1, false);
            }
            var volume = new Grid3D(w, h, d, (float) x.origin(), (float) y.origin(), (float) z.origin(),
                    (float) x.step(), (float) y.step(), (float) z.step());
            float[] data = run(4 * volume.count(), 3, 2, (e, b, o) -> gpu.encodeWithGradient3D(e, volume, b, o));
            analyticRecords(n, ref, data, gpu.fill3D(volume), x, y, z, w, h, d, false);
        }
        x = new Axis(x.origin() + 0x1p40, x.step(), 3);
        y = new Axis(y.origin() - 0x1p41, y.step(), -8);
        z = new Axis(z.origin() + 0x1p36, z.step(), 4);
        // Reuse a prepared window for a seed different from the one it captured.
        n.SetSeed(17);
        if (testPlane) try (var world = GpuWorldNoise.prepare2D(device, n, w, h, x, y)) {
            float[] data = run(3 * world.count(), 1, 4, (e, b, o) -> world.encodeWithGradient(e, seed, b, o));
            analyticRecords(n, ref, data, world.fill(seed), x, y, null, w, h, 1, true);
        }
        try (var world = GpuWorldNoise.prepare3D(device, n, w, h, d, x, y, z)) {
            float[] data = world.fillWithGradient(seed);
            analyticRecords(n, ref, data, world.fill(seed), x, y, z, w, h, d, true);
        }
    }

    private void analyticRecords(FastNoiseLite n, NoiseDerivatives ref, float[] gpu, float[] scalar,
            Axis x, Axis y, Axis z, int width, int height, int depth, boolean prepared) {
        int channels = z == null ? 3 : 4;
        float[] expected = new float[channels];
        var settings = Settings.of(n);
        for (int k = 0, point = 0; k < depth; k++) for (int j = 0; j < height; j++) for (int i = 0; i < width; i++, point++) {
            if (z == null) ref.getNoiseWithGradient2D(x.coordinate(i), y.coordinate(j), expected, 0);
            else ref.getNoiseWithGradient3D(x.coordinate(i), y.coordinate(j), z.coordinate(k), expected, 0);
            int base = point * channels;
            assertEquals(scalar[point], gpu[base], GpuNoise.tolerance(settings, null, scalar[point]), "fused value vs scalar dispatch");
            for (int c = 0; c < channels; c++) {
                double error = Math.abs(gpu[base + c] - expected[c]);
                double tolerance = (prepared ? 3e-6 : 2e-5) * (1 + Math.abs(expected[c]));
                if (!(error <= tolerance)) fail(settings + " prepared=" + prepared + " dimensions=" + (channels - 1)
                        + " point=" + point + " channel=" + c + " GPU=" + gpu[base + c] + " Java=" + expected[c]);
                worstFacade = Math.max(worstFacade, error);
                worstRatio = Math.max(worstRatio, error / tolerance);
                elements++;
                if (gpu[base + c] != expected[c]) inexact++;
            }
        }
    }

    @Test void analyticReadbackOffsetsAndWindowOverlap() {
        var n = base(NoiseType.OpenSimplex2S, FractalType.HybridMulti, RotationType3D.ImproveXYPlanes, true);
        var tile = new Grid2D(67, 2, 3, 0, -0.75f, 0);
        var grid = new Grid3D(67, 2, 2, 3, -7, 1, -0.75f, 0, 0.5f);
        try (var gpu = GpuNoise.create(device, n)) {
            float[] packed = gpu.fillWithGradient2D(tile);
            float[] host = new float[packed.length + 2];
            java.util.Arrays.fill(host, SENTINEL);
            gpu.fillWithGradient2D(tile, host, 1);
            assertArrayEquals(packed, java.util.Arrays.copyOfRange(host, 1, host.length - 1));
            assertEquals(SENTINEL, host[0]); assertEquals(SENTINEL, host[host.length - 1]);
            packed = gpu.fillWithGradient3D(grid);
            host = new float[packed.length + 2];
            java.util.Arrays.fill(host, SENTINEL);
            gpu.fillWithGradient3D(grid, host, 1);
            assertArrayEquals(packed, java.util.Arrays.copyOfRange(host, 1, host.length - 1));
            assertEquals(SENTINEL, host[0]); assertEquals(SENTINEL, host[host.length - 1]);
        }
        var x = new Axis(0x1p40, 0.125);
        var y = new Axis(-0x1p42, -0.3125);
        var z = new Axis(0x1p39, 0.5);
        try (var left = GpuWorldNoise.prepare3D(device, n, 67, 3, 2, x, y, z);
             var right = GpuWorldNoise.prepare3D(device, n, 5, 3, 2, shifted(x, 66), y, z)) {
            float[] a = left.fillWithGradient();
            float[] b = new float[2 + (int) right.count() * 4];
            java.util.Arrays.fill(b, SENTINEL);
            right.fillWithGradient(n.GetSeed(), b, 1);
            assertEquals(SENTINEL, b[0]); assertEquals(SENTINEL, b[b.length - 1]);
            for (int row = 0; row < 6; row++) for (int c = 0; c < 4; c++) {
                assertEquals(Float.floatToRawIntBits(a[4 * (row * 67 + 66) + c]), Float.floatToRawIntBits(b[1 + 20 * row + c]));
            }
        }
    }

    @Test void largeWorldMatchesJavaForSourcesRotationsAndFractals() {
        Axis x = new Axis(0x1p40 + 0.375, 0.1375, 4_294_967_291L);
        Axis y = new Axis(-0x1p41 + 0.125, -0.375, -19);
        Axis z = new Axis(0x1p36, 0.675, 7);
        for (NoiseType type : NoiseType.values()) for (FractalType fractal : FractalType.values()) {
            for (RotationType3D rotation : RotationType3D.values()) {
                var n = base(type, fractal, rotation, true);
                n.SetFrequency(0.4375f);
                n.SetFractalLacunarity(-1.875f);
                if (rotation == RotationType3D.None) checkWorld(n, 67, 3, 1, x, y, null);
                checkWorld(n, 9, 3, 2, x, y, z);
            }
        }
    }

    private void checkWorld(FastNoiseLite n, int width, int height, int depth, Axis x, Axis y, Axis z) {
        int seed = Integer.MAX_VALUE - 1;
        Settings settings = Settings.of(n);
        try (var world = z == null ? GpuWorldNoise.prepare2D(device, n, width, height, x, y)
                : GpuWorldNoise.prepare3D(device, n, width, height, depth, x, y, z)) {
            float[] result = run(world.count(), 3, 5, (e, b, off) -> world.encode(e, seed, b, off));
            float[] expected = new float[result.length];
            int slot = 0;
            for (int k = 0; k < depth; k++) for (int j = 0; j < height; j++) for (int i = 0; i < width; i++) {
                double wx = x.origin() + (x.first() + i) * x.step();
                double wy = y.origin() + (y.first() + j) * y.step();
                expected[slot++] = z == null ? n.getNoiseWithSeed(seed, wx, wy)
                        : n.getNoiseWithSeed(seed, wx, wy, z.origin() + (z.first() + k) * z.step());
            }
            compare("world " + settings, settings, null, result, expected, expected);
        }
    }

    @Test void largeWorldPowerOfTwoOctavesKeepAllCellAndFractionBits() {
        Axis x = new Axis(0x1p40 + 0.5, 0.1875), y = new Axis(-0x1p41, -0.875), z = new Axis(0x1p38 - 0.25, 0.625);
        for (var type : NoiseType.values()) for (var fractal : new FractalType[]{FractalType.FBm, FractalType.HybridMulti}) {
            var n = base(type, fractal, RotationType3D.ImproveXYPlanes, true);
            n.SetFractalLacunarity(2);
            checkWorld(n, 23, 3, 3, x, y, z);
            checkWorld(n, 23, 3, 1, x, y, null);
            try (var w = GpuWorldNoise.prepare3D(device, n, 23, 3, 3, x, y, z)) {
                assertEquals(8 * 3 * w.count(), w.coordinateBytes(), "one table for all five rotated octaves");
            }
        }
        var n = new FastNoiseLite(1337);
        n.SetNoiseType(NoiseType.OpenSimplex2);
        n.SetFrequency(1);
        n.SetFractalType(FractalType.FBm);
        n.SetFractalOctaves(3);
        n.SetFractalLacunarity(0x1p31f);
        // Zero-sum rotation produces opposing signed half ties. Octave shifts are 0, 31 and 62.
        checkWorld(n, 1, 1, 1, new Axis(0.5, 0), new Axis(-0.5, 0), new Axis(0, 0));
        n.SetFractalLacunarity(0x1p16f);
        checkWorld(n, 3, 3, 3, new Axis(0x1p24, 0.375), new Axis(-0x1p24, 0.5), new Axis(0.25, 1));
        // Small non-dyadic fractions need explicit per-octave cells. Their full precision is retained.
        n.SetFractalLacunarity(2);
        var tiny = new Axis(-0.1137, 0.0039);
        checkWorld(n, 5, 3, 1, tiny, tiny, null);
        try (var w = GpuWorldNoise.prepare2D(device, n, 5, 3, tiny, tiny)) {
            assertEquals(8 * 2 * 3 * w.count(), w.coordinateBytes());
        }
    }

    @Test void largeWorldBenchmarkGridsMatchBulkCpuFills() {
        for (var config : NoiseBenchmarkConfigs.perlinAndSimplexFbm()) {
            var settings = Settings.of(config.noise());
            for (var shape : NoiseBenchmarkConfigs.WORLD_GRIDS) {
                float[] cpu = new float[shape.samples()];
                shape.fill(config.noise(), cpu, ForkJoinPool.commonPool());
                try (var window = shape.prepare(device, config.noise())) {
                    compare("world bulk " + config.name() + " " + shape.dimensions(), settings, null,
                            window.fill(), cpu, null);
                }
            }
        }
    }

    @Test void largeWorldCellularHalfTiesAndHashWrap() {
        var x = new Axis(0x1p32 - 2.5, 0.5);
        var y = new Axis(-0x1p31 - 1.5, 0.5);
        var z = new Axis(-0x1p32 + 1.5, -0.5);
        for (var df : CellularDistanceFunction.values()) for (var rt : CellularReturnType.values()) {
            var n = new FastNoiseLite(-72);
            n.SetNoiseType(NoiseType.Cellular); n.SetFrequency(1);
            n.SetCellularDistanceFunction(df); n.SetCellularReturnType(rt);
            n.SetCellularJitter(0);
            checkWorld(n, 9, 5, 1, x, y, null);
            checkWorld(n, 9, 5, 3, x, y, z);
        }
    }

    @Test void independentWorldWindowsShareEveryFaceAtLargeIndices() {
        var n = base(NoiseType.OpenSimplex2, FractalType.FBm, RotationType3D.ImproveXZPlanes, true);
        long first = (1L << 43) + 71;
        Axis x = new Axis(733.125, 0.217, first), y = new Axis(-17, -0.341, -first), z = new Axis(13, 0.457, first);
        // The double coordinates change throughout this tile, even though FP32 collapses its entire x axis.
        assertEquals((float) x.coordinate(0), (float) x.coordinate(12));
        try (var full = GpuWorldNoise.prepare3D(device, n, 13, 9, 7, x, y, z)) {
            float[] reference = full.fill();
            assertFalse(reference[0] == reference[1] && reference[1] == reference[2]);
            for (int dz : new int[]{0, 3}) for (int dy : new int[]{0, 4}) for (int dx : new int[]{0, 6}) {
                try (var sub = GpuWorldNoise.prepare3D(device, n, 7, 5, 4, shifted(x, dx), shifted(y, dy), shifted(z, dz))) {
                    float[] tile = sub.fill();
                    for (int k = 0; k < 4; k++) for (int j = 0; j < 5; j++) for (int i = 0; i < 7; i++) {
                        assertEquals(Float.floatToRawIntBits(reference[((k + dz) * 9 + j + dy) * 13 + i + dx]),
                                Float.floatToRawIntBits(tile[(k * 5 + j) * 7 + i]));
                    }
                }
            }
        }
        n.SetNoiseType(NoiseType.Perlin);
        try (var left = GpuWorldNoise.prepare2D(device, n, 7, 9, x, y);
             var right = GpuWorldNoise.prepare2D(device, n, 5, 9, shifted(x, 6), y)) {
            float[] a = left.fill(), b = right.fill();
            for (int j = 0; j < 9; j++) assertEquals(Float.floatToRawIntBits(a[j * 7 + 6]), Float.floatToRawIntBits(b[j * 5]));
            float[] other = new float[a.length + 2];
            java.util.Arrays.fill(other, SENTINEL);
            left.fill(19, other, 1);
            assertEquals(SENTINEL, other[0]); assertEquals(SENTINEL, other[other.length - 1]);
            assertEquals(n.getNoiseWithSeed(19, x.coordinate(0), y.coordinate(0)), other[1], 1e-6f);
            assertNotEquals(a[0], other[1]);
            n.SetSeed(61);
            assertArrayEquals(a, left.fill());
        }
    }

    private static Axis shifted(Axis a, long by) { return new Axis(a.origin(), a.step(), a.first() + by); }

    @Test void consecutiveSliceFramesKeepIndependentTimeAndOutput() {
        var n = base(NoiseType.OpenSimplex2S, FractalType.FBm, RotationType3D.None, true);
        int count = (int) SLICE.count();
        try (var gpu = GpuNoise.create(device, n)) {
            float[] pair = run(2L * count, 3, 7, (e, b, off) -> {
                gpu.encode4D(e, SLICE, -0.75f, b, off);
                gpu.encode4D(e, SLICE, 1.375f, b, off + count);
            });
            float[] first = java.util.Arrays.copyOf(pair, count);
            float[] second = java.util.Arrays.copyOfRange(pair, count, pair.length);
            compareSlice(n, SLICE, -0.75f, first, 1e-5f);
            compareSlice(n, SLICE, 1.375f, second, 1e-5f);
            assertFalse(java.util.Arrays.equals(first, second));
            float[] reused = new float[count + 2];
            java.util.Arrays.fill(reused, SENTINEL);
            gpu.fill4D(SLICE, -0.75f, reused, 1);
            assertEquals(SENTINEL, reused[0]);
            assertEquals(SENTINEL, reused[count + 1]);
            assertArrayEquals(first, java.util.Arrays.copyOfRange(reused, 1, count + 1));
        }
    }

    @Test void warpedVolumeReadbackSupportsDestinationReuse() {
        var w = new FastNoiseLite(42);
        w.SetDomainWarpAmp(0f);
        var s = Settings.of(base(NoiseType.Value, FractalType.None, RotationType3D.None, false));
        var grid = new Grid3D(129, 4, 2, -17, 3, 7, 0.5f, 0, -2);
        float[] expected = GpuNoiseReference.fill3D(s, grid);
        float[] dest = new float[expected.length + 2];
        java.util.Arrays.fill(dest, SENTINEL);
        try (var gpu = GpuNoise.createWarped(device, Settings.of(w), s).prepare()) {
            gpu.fill3D(grid, dest, 1);
            assertEquals(SENTINEL, dest[0]);
            assertEquals(SENTINEL, dest[dest.length - 1]);
            compare("zero-amplitude warp", s, Settings.of(w), java.util.Arrays.copyOfRange(dest, 1, dest.length - 1), expected, null);
        }
    }

    @Test void gradientsAndNormalsOfSampledGrids() {
        int width = 67, height = 5, depth = 3, offset = 7;
        var tile = new Grid2D(width, height, 2, -4, -2, 0.5f);
        var volume = new Grid3D(width, height, depth, 2, -4, 7, -2, 0.5f, 4);
        var input = ByteBuffer.allocate(4 * (offset + width * height * depth)).order(ByteOrder.LITTLE_ENDIAN);
        for (int z = 0; z < depth; z++) for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) {
            int i = (z * height + y) * width + x;
            input.putFloat(4 * (offset + i), 4 * x * x + 3 * y - 8 * z);
        }
        try (var deriv = new GpuGridDerivatives(device); var src = buffer(input.capacity() / 4)) {
            float[] g2 = run(2 * tile.count(), 3, 9, (e, b, o) -> {
                e.upload(src, input.array());
                deriv.encodeGradients2D(e, tile, src, offset, b, o);
            });
            float[] n2 = run(3 * tile.count(), 5, 9, (e, b, o) -> deriv.encodeHeightNormals2D(e, tile, -2, src, offset, b, o));
            float[] g3 = run(3 * volume.count(), 1, 9, (e, b, o) -> deriv.encodeGradients3D(e, volume, src, offset, b, o));
            float[] n3 = run(3 * volume.count(), 5, 9, (e, b, o) -> deriv.encodeSurfaceNormals3D(e, volume, src, offset, b, o));
            for (int i = 0; i < volume.count(); i++) {
                int x = i % width;
                double dx = x == 0 ? -2 : x == width - 1 ? 2 - 4 * x : -4 * x;
                assertEquals(dx, g3[3 * i]);
                assertEquals(6, g3[3 * i + 1]);
                assertEquals(-2, g3[3 * i + 2]);
                assertUnit(n3, i, dx, 6, -2);
                if (i < tile.count()) {
                    assertEquals(dx, g2[2 * i]);
                    assertEquals(6, g2[2 * i + 1]);
                    assertUnit(n2, i, dx * 2, 12, 1);
                }
            }
        }
    }

    private static void assertUnit(float[] packed, int point, double x, double y, double z) {
        double len = Math.sqrt(x * x + y * y + z * z);
        assertEquals(x / len, packed[3 * point], 3e-6);
        assertEquals(y / len, packed[3 * point + 1], 3e-6);
        assertEquals(z / len, packed[3 * point + 2], 3e-6);
    }

    @Test void derivativeLimitsAndFlatNormals() {
        var line = new Grid3D(2, 1, 1, 0, 0, 0, 2, 0, 0);
        try (var op = new GpuGridDerivatives(device); var src = buffer(2); var dst = buffer(6); var e = device.encoder()) {
            float[] flat = run(6, 3, 7, (enc, b, o) -> {
                enc.fill(src, Float.floatToIntBits(0.125f));
                op.encodeSurfaceNormals3D(enc, line, src, 0, b, o);
            });
            assertArrayEquals(new float[]{0, 1, 0, 0, 1, 0}, flat);
            var extreme = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            extreme.putFloat(-Float.MAX_VALUE).putFloat(Float.MAX_VALUE);
            float[] slopes = run(6, 0, 1, (enc, b, o) -> {
                enc.upload(src, extreme.array());
                op.encodeGradients3D(enc, line, src, 0, b, o);
            });
            assertEquals(Float.MAX_VALUE, slopes[0]);
            assertEquals(Float.MAX_VALUE, slopes[3]);
            assertEquals(0f, slopes[2]);
            assertThrows(IllegalArgumentException.class, () -> op.encodeGradients3D(e, line, src, 1, dst, 0));
            assertThrows(IllegalArgumentException.class, () -> op.encodeGradients3D(e, line, src, 0, dst, 1));
            assertThrows(IllegalArgumentException.class, () -> op.encodeGradients3D(e, line, src, 0, dst, Long.MAX_VALUE));
            var bad = new Grid2D(2, 1, 0, 0, 0, 0);
            assertThrows(IllegalArgumentException.class, () -> op.encodeGradients2D(e, bad, src, 0, dst, 0));
            try (var view = dst.slice(0, 8)) {
                var alias = assertThrows(ComputeException.class, () -> op.encodeGradients3D(e, line, view, 0, dst, 0));
                assertEquals(ComputeException.Code.INVALID_ARGUMENT, alias.code());
            }
            for (float slope : new float[]{0.00005f, 0.0001f}) {
                var bytes = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
                bytes.putFloat(0).putFloat(2 * slope);
                float[] normal = run(6, 0, 1, (enc, b, o) -> {
                    enc.upload(src, bytes.array());
                    op.encodeSurfaceNormals3D(enc, line, src, 0, b, o);
                });
                float[] expected = slope < 0.0001f ? new float[]{0, 1, 0} : new float[]{1, 0, 0};
                assertArrayEquals(expected, java.util.Arrays.copyOf(normal, 3), 1e-6f);
            }
            op.close();
            assertThrows(IllegalStateException.class, () -> op.encodeGradients3D(e, line, src, 0, dst, 0));
        }
    }

    @Test void warpedVolumeFeedsDerivativesInOneSubmission() {
        var s = Settings.of(base(NoiseType.Perlin, FractalType.FBm, RotationType3D.None, false));
        var warp = Settings.of(new FastNoiseLite(-31));
        var grid = new Grid3D(69, 3, 4, -10, 4, 2, -0.5f, 2, 1.25f);
        // Use the scalar GPU output as the independent finite-difference oracle.
        try (var generator = GpuNoise.createWarped(device, warp, s); var op = new GpuGridDerivatives(device);
             var src = buffer(grid.count() + 7)) {
            float[] field = generator.fill3D(grid);
            float[] actual = run(3 * grid.count(), 3, 9, (e, b, o) -> {
                generator.encode3D(e, grid, src, 7);
                op.encodeGradients3D(e, grid, src, 7, b, o);
            });
            for (int z = 0; z < grid.depth(); z++) for (int y = 0; y < grid.height(); y++) for (int x = 0; x < grid.width(); x++) {
                int i = (z * grid.height() + y) * grid.width() + x;
                checkSlope(field, i, x, grid.width(), 1, grid.stepX(), actual[3 * i]);
                checkSlope(field, i, y, grid.height(), grid.width(), grid.stepY(), actual[3 * i + 1]);
                checkSlope(field, i, z, grid.depth(), grid.width() * grid.height(), grid.stepZ(), actual[3 * i + 2]);
            }
        }
    }

    private static void checkSlope(float[] field, int i, int axis, int size, int stride, float step, float result) {
        double expected = slope(field, i, axis, size, stride, step);
        assertEquals(expected, result, 1e-7 + Math.abs(expected) * 2e-6);
    }

    private static double slope(float[] field, int i, int axis, int size, int stride, float step) {
        int left = Math.max(axis - 1, 0), right = Math.min(axis + 1, size - 1);
        double delta = (double) field[i + (right - axis) * stride] - field[i + (left - axis) * stride];
        return delta / ((double) step * (right - left));
    }

    private record GraphLeaf(NoiseNode node, Settings settings) { }

    private static GraphLeaf leaf(NoiseNode node, NoiseType type, float frequency, RotationType3D rotation) {
        var noise = new FastNoiseLite();
        noise.SetNoiseType(type);
        noise.SetFrequency(frequency);
        noise.SetRotationType3D(rotation);
        return new GraphLeaf(node, Settings.of(noise));
    }

    @Test void graphLeavesMatchIndependentFp32SourcesIn2DAnd3D() {
        var g = NoiseGraph.create();
        var configured = new FastNoiseLite(17);
        configured.SetFractalType(FractalType.FBm);
        configured.SetFrequency(0.0625f);
        configured.SetFractalOctaves(4);
        var cell = new FastNoiseLite();
        cell.SetNoiseType(NoiseType.Cellular);
        cell.SetFrequency(0.125f);
        cell.SetCellularDistanceFunction(CellularDistanceFunction.Manhattan);
        cell.SetCellularReturnType(CellularReturnType.Distance2Add);
        cell.SetCellularJitter(0.75f);
        var tile = new Grid2D(67, 5, -19, 2.25f, 0.5f, -0.25f);
        var volume = new Grid3D(67, 3, 2, -7, 3, -2, 0.5f, -0.25f, 1.25f);
        for (var test : java.util.List.of(
                leaf(g.perlin().frequency(0.25), NoiseType.Perlin, 0.25f, RotationType3D.None),
                leaf(g.simplex().frequency(0.0625), NoiseType.OpenSimplex2, 0.0625f, RotationType3D.None),
                leaf(g.simplexSmooth().rotation(NoiseTypes.RotationType3D.ImproveXYPlanes).frequency(0.125),
                        NoiseType.OpenSimplex2S, 0.125f, RotationType3D.ImproveXYPlanes),
                leaf(g.simplex().rotation(NoiseTypes.RotationType3D.ImproveXZPlanes).frequency(0.125),
                        NoiseType.OpenSimplex2, 0.125f, RotationType3D.ImproveXZPlanes),
                leaf(g.value().frequency(-0.125), NoiseType.Value, -0.125f, RotationType3D.None),
                leaf(g.valueCubic().frequency(0.25), NoiseType.ValueCubic, 0.25f, RotationType3D.None),
                new GraphLeaf(g.cellular(NoiseTypes.CellularDistanceFunction.Manhattan,
                        NoiseTypes.CellularReturnType.Distance2Add, 0.75).frequency(0.125), Settings.of(cell)),
                new GraphLeaf(g.fastNoiseLite(NoiseSettings.from(configured)), Settings.of(configured)))) {
            var ref = new GpuNoiseReference(test.settings());
            try (var gpu = GpuNoiseGraph.compile(device, test.node())) {
                for (int seed : new int[]{0, -939}) {
                    float[] actual = gpu.fill2D(seed, tile), expected = new float[actual.length], java = new float[actual.length];
                    for (int y = 0, i = 0; y < tile.height(); y++) for (int x = 0; x < tile.width(); x++, i++) {
                        expected[i] = ref.noise2D(seed, tile.x(x), tile.y(y));
                        java[i] = (float) test.node().evaluate2D(seed, tile.x(x), tile.y(y));
                    }
                    compare("graph 2D " + test.node().getNodeType(), test.settings(), null, actual, expected, java);
                    actual = run(volume.count(), 7, 11, (e, b, o) -> gpu.encode3D(e, seed, volume, b, o));
                    expected = new float[actual.length]; java = new float[actual.length];
                    int i = 0;
                    for (int z = 0; z < volume.depth(); z++) for (int y = 0; y < volume.height(); y++) for (int x = 0; x < volume.width(); x++, i++) {
                        expected[i] = ref.noise3D(seed, volume.x(x), volume.y(y), volume.z(z));
                        java[i] = (float) test.node().evaluate3D(seed, volume.x(x), volume.y(y), volume.z(z));
                    }
                    compare("graph 3D " + test.node().getNodeType(), test.settings(), null, actual, expected, java);
                }
            }
        }
    }

    @Test void graphCombinersMatchTheFp32ExpressionAndRespectOutputRanges() {
        var g = NoiseGraph.create();
        var a = g.perlin().frequency(0.03125);
        var b = g.value().frequency(0.0625);
        var shared = a.add(b).abs();
        var root = g.blend(shared.multiply(a).min(b), shared.subtract(b).invert().max(a),
                b.add(g.constant(0.375))).clamp(-0.6, 0.7);
        var na = new FastNoiseLite(); na.SetNoiseType(NoiseType.Perlin); na.SetFrequency(0.03125f);
        var nb = new FastNoiseLite(); nb.SetNoiseType(NoiseType.Value); nb.SetFrequency(0.0625f);
        var refA = new GpuNoiseReference(Settings.of(na));
        var refB = new GpuNoiseReference(Settings.of(nb));
        var tile = new Grid2D(131, 7, -93.25f, 51.5f, 1.25f, -3.5f);
        var volume = new Grid3D(67, 4, 3, -16, 7, 2, 0.5f, -0.25f, 1.5f);
        double worst = 0;
        try (var gpu = GpuNoiseGraph.compile(device, root)) {
            for (int seed : new int[]{Integer.MIN_VALUE, 441}) {
                float[] v = run(tile.count(), 5, 8, (e, buf, o) -> gpu.encode2D(e, seed, tile, buf, o));
                for (int y = 0; y < tile.height(); y++) for (int x = 0; x < tile.width(); x++) {
                    float expected = graphExpression(refA.noise2D(seed, tile.x(x), tile.y(y)), refB.noise2D(seed, tile.x(x), tile.y(y)));
                    worst = Math.max(worst, Math.abs(expected - v[y * tile.width() + x]));
                }
                float[] result = new float[(int) volume.count() + 8];
                java.util.Arrays.fill(result, SENTINEL);
                gpu.fill3D(seed, volume, result, 3);
                for (int z = 0; z < volume.depth(); z++) for (int y = 0; y < volume.height(); y++) for (int x = 0; x < volume.width(); x++) {
                    float expected = graphExpression(refA.noise3D(seed, volume.x(x), volume.y(y), volume.z(z)),
                            refB.noise3D(seed, volume.x(x), volume.y(y), volume.z(z)));
                    worst = Math.max(worst, Math.abs(expected - result[3 + (z * volume.height() + y) * volume.width() + x]));
                }
                assertEquals(SENTINEL, result[2]);
                assertEquals(SENTINEL, result[3 + (int) volume.count()]);
            }
        }
        System.out.println(device.adapter().backend() + " composed graph max absolute error vs FP32 expression: " + worst);
        assertEquals(0, worst, 0);
    }

    private static float graphExpression(float a, float b) {
        float shared = Math.abs(a + b);
        float low = Math.min(shared * a, b), high = Math.max(-(shared - b), a);
        return Math.clamp(low + (high - low) * (b + 0.375f), -0.6f, 0.7f);
    }

    @Test void graphConstantsAndLongSharedChains() {
        var g = NoiseGraph.create();
        var tile = new Grid2D(1, 1, 0, 0, 0, 0);
        var minus = g.constant(-0.0);
        var plus = g.constant(0.0);
        for (var root : java.util.List.of(minus, minus.min(plus), minus.max(plus), minus.clamp(-0.0, 0.0))) {
            try (var gpu = GpuNoiseGraph.compile(device, root)) {
                assertEquals(Float.floatToRawIntBits((float) root.evaluate2D(0, 0, 0)),
                        Float.floatToRawIntBits(gpu.fill2D(0, tile)[0]));
            }
        }
        NoiseNode chain = g.constant(0.125);
        var increment = g.constant(0.25);
        for (int i = 0; i < 200; i++) chain = chain.add(increment);
        try (var gpu = GpuNoiseGraph.compile(device, chain)) {
            assertEquals(50.125f, gpu.fill2D(42, tile)[0]);
        }
    }

    @Test void graphFeedsNormalsWithoutAnIntermediateReadback() {
        var g = NoiseGraph.create();
        var root = g.perlin().frequency(0.0625).add(g.valueCubic().frequency(0.125));
        var volume = new Grid3D(69, 4, 3, -5, -2, 1, 1, 1, 1);
        try (var graph = GpuNoiseGraph.compile(device, root); var op = new GpuGridDerivatives(device);
             var field = buffer(volume.count() + 7)) {
            float[] normals = run(3 * volume.count(), 1, 7, (e, out, o) -> {
                graph.encode3D(e, 73, volume, field, 7);
                op.encodeSurfaceNormals3D(e, volume, field, 7, out, o);
            });
            float[] sampled = new float[(int) volume.count()];
            for (int z = 0; z < volume.depth(); z++) for (int y = 0; y < volume.height(); y++) for (int x = 0; x < volume.width(); x++) {
                int i = (z * volume.height() + y) * volume.width() + x;
                sampled[i] = (float) root.evaluate3D(73, volume.x(x), volume.y(y), volume.z(z));
            }
            for (int z = 0; z < volume.depth(); z++) for (int y = 0; y < volume.height(); y++) for (int x = 0; x < volume.width(); x++) {
                int i = (z * volume.height() + y) * volume.width() + x;
                assertUnit(normals, i, slope(sampled, i, x, volume.width(), 1, 1),
                        slope(sampled, i, y, volume.height(), volume.width(), 1),
                        slope(sampled, i, z, volume.depth(), volume.width() * volume.height(), 1));
            }
        }
    }

    @Test void genericKernelsMatchTheSpecializedOnes() {
        boolean was = GpuNoise.specialize;
        GpuNoise.specialize = false;
        try {
            var s = Settings.of(base(NoiseType.Cellular, FractalType.PingPong, RotationType3D.None, true));
            check2D(s, GRID_2D, 0);
            try (var gpu = GpuNoise.create(device, s)) {
                compareSlice(s.toFastNoiseLite(), SLICE, 1.25f, gpu.fill4D(SLICE, 1.25f), 1e-5f);
            }
            check3D(Settings.of(base(NoiseType.OpenSimplex2, FractalType.Ridged, RotationType3D.None, false)), GRID_3D, 0);
            var w = new FastNoiseLite(4); w.SetFractalType(FractalType.DomainWarpIndependent); w.SetDomainWarpType(DomainWarpType.OpenSimplex2Reduced);
            checkWarped(Settings.of(w), s, GRID_2D, 0);
            checkWarped(Settings.of(w), s, GRID_3D, 3);
        } finally {
            GpuNoise.specialize = was;
        }
    }
}
