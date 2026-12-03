package org.dynamisengine.gpu.noise;

import static org.junit.jupiter.api.Assertions.*;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import com.cognitivedynamics.noisegen.FastNoiseLite.CellularDistanceFunction;
import com.cognitivedynamics.noisegen.FastNoiseLite.CellularReturnType;
import com.cognitivedynamics.noisegen.FastNoiseLite.DomainWarpType;
import com.cognitivedynamics.noisegen.FastNoiseLite.FractalType;
import com.cognitivedynamics.noisegen.FastNoiseLite.NoiseType;
import com.cognitivedynamics.noisegen.FastNoiseLite.RotationType3D;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.EnumSet;
import java.util.concurrent.ForkJoinPool;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.noise.GpuNoise.Grid2D;
import org.dynamisengine.gpu.noise.GpuNoise.Grid3D;
import org.dynamisengine.gpu.noise.GpuNoise.Settings;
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

    @BeforeEach void open() {
        var adapter = provider().adapters().getFirst();
        device = adapter.open();
        worstRatio = 0; elements = 0; inexact = 0; signedZeros = 0; worstFacade = 0;
    }

    @AfterEach void close(TestInfo info) {
        System.out.printf("%s %s: %d elements, %d not bit-exact (%d more differ only in the sign of zero), worst error/tolerance %.3g, worst |gpu - facade| %.3g %s%n",
                device.adapter().backend(), info.getDisplayName(), elements, inexact, signedZeros, worstRatio, worstFacade, worstFacadeAt);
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

    @Test void genericKernelsMatchTheSpecializedOnes() {
        boolean was = GpuNoise.specialize;
        GpuNoise.specialize = false;
        try {
            var s = Settings.of(base(NoiseType.Cellular, FractalType.PingPong, RotationType3D.None, true));
            check2D(s, GRID_2D, 0);
            check3D(Settings.of(base(NoiseType.OpenSimplex2, FractalType.Ridged, RotationType3D.None, false)), GRID_3D, 0);
            var w = new FastNoiseLite(4); w.SetFractalType(FractalType.DomainWarpIndependent); w.SetDomainWarpType(DomainWarpType.OpenSimplex2Reduced);
            checkWarped(Settings.of(w), s, GRID_2D, 0);
            checkWarped(Settings.of(w), s, GRID_3D, 3);
        } finally {
            GpuNoise.specialize = was;
        }
    }
}
