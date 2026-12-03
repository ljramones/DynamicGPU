package org.dynamisengine.gpu.noise;

import static org.junit.jupiter.api.Assertions.*;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import com.cognitivedynamics.noisegen.FastNoiseLite.CellularDistanceFunction;
import com.cognitivedynamics.noisegen.FastNoiseLite.CellularReturnType;
import com.cognitivedynamics.noisegen.FastNoiseLite.DomainWarpType;
import com.cognitivedynamics.noisegen.FastNoiseLite.FractalType;
import com.cognitivedynamics.noisegen.FastNoiseLite.NoiseType;
import org.dynamisengine.gpu.noise.GpuNoise.Grid2D;
import org.dynamisengine.gpu.noise.GpuNoise.Grid3D;
import org.dynamisengine.gpu.noise.GpuNoise.Settings;
import org.junit.jupiter.api.Test;

/**
 * The CPU reference is FastNoiseLite's function: where the float and double coordinate pipelines coincide (power of
 * two frequency and lacunarity, exactly representable coordinates, no 2D skew or 3D rotation), it equals the facade
 * bit for bit. With rounding, it stays within the documented float-coordinate difference.
 */
class GpuNoiseReferenceTest {
    static final NoiseType[] UNSKEWED = {NoiseType.Cellular, NoiseType.Perlin, NoiseType.ValueCubic, NoiseType.Value};

    static FastNoiseLite noise(NoiseType type, FractalType fractal, float frequency) {
        var n = new FastNoiseLite(4242);
        n.SetNoiseType(type); n.SetFractalType(fractal); n.SetFrequency(frequency);
        n.SetFractalOctaves(4); n.SetFractalGain(0.55f); n.SetFractalWeightedStrength(0.3f); n.SetFractalPingPongStrength(2.5f);
        return n;
    }

    @Test void equalsTheFacadeWhereNoCoordinateRounds() {
        int checked = 0;
        for (NoiseType type : UNSKEWED) {
            for (FractalType fractal : FractalType.values()) {
                for (CellularReturnType rt : type == NoiseType.Cellular ? CellularReturnType.values() : new CellularReturnType[] {CellularReturnType.Distance}) {
                    var n = noise(type, fractal, 1f / 64);
                    n.SetCellularReturnType(rt); n.SetCellularDistanceFunction(CellularDistanceFunction.Euclidean);
                    var s = Settings.of(n);
                    var g2 = new Grid2D(37, 23, -700f, 300.5f, 3.25f, 1.5f);
                    float[] ref = GpuNoiseReference.fill2D(s, g2), facade = new float[ref.length];
                    n.fillGrid2D(s.seed(), facade, 0, g2.width(), g2.height(), g2.originX(), g2.originY(), g2.stepX(), g2.stepY());
                    for (int i = 0; i < ref.length; i++) assertEquals(Float.floatToRawIntBits(facade[i]), Float.floatToRawIntBits(ref[i]), s + " 2D element " + i);
                    var g3 = new Grid3D(11, 7, 5, 100.25f, -64f, 9f, 2.5f, 4f, 0.75f);
                    ref = GpuNoiseReference.fill3D(s, g3); facade = new float[ref.length];
                    n.fillGrid3D(s.seed(), facade, 0, g3.width(), g3.height(), g3.depth(), g3.originX(), g3.originY(), g3.originZ(), g3.stepX(), g3.stepY(), g3.stepZ());
                    for (int i = 0; i < ref.length; i++) assertEquals(Float.floatToRawIntBits(facade[i]), Float.floatToRawIntBits(ref[i]), s + " 3D element " + i);
                    checked++;
                }
            }
        }
        System.out.println("reference = facade bit for bit in " + checked + " configurations");
    }

    @Test void basicGridWarpEqualsTheFacadeWhereNoCoordinateRounds() {
        for (FractalType mode : new FractalType[] {FractalType.None, FractalType.DomainWarpProgressive, FractalType.DomainWarpIndependent}) {
            var w = new FastNoiseLite(77);
            w.SetDomainWarpType(DomainWarpType.BasicGrid); w.SetFractalType(mode); w.SetFrequency(1f / 32); w.SetDomainWarpAmp(30f);
            var ref = new GpuNoiseReference(Settings.of(w));
            for (int j = 0; j < 40; j++) for (int i = 0; i < 40; i++) {
                float[] p = {-500f + 7.25f * i, 120f + 3.5f * j};
                var v = new FastNoiseLite.Vector2(p[0], p[1]);
                w.DomainWarp(v); ref.warp2D(p);
                assertEquals(Float.floatToRawIntBits(v.x), Float.floatToRawIntBits(p[0]), mode + " x at " + i + "," + j);
                assertEquals(Float.floatToRawIntBits(v.y), Float.floatToRawIntBits(p[1]), mode + " y at " + i + "," + j);
            }
        }
    }

    /** With coordinate rounding, the reference's difference from the facade is the float-coordinate effect, small. */
    @Test void staysNearTheFacadeWithRounding() {
        double worstNoise = 0, worstWarp = 0;
        for (NoiseType type : NoiseType.values()) {
            for (FractalType fractal : new FractalType[] {FractalType.None, FractalType.FBm, FractalType.Ridged}) {
                var n = noise(type, fractal, 0.0137f);
                n.SetFractalLacunarity(1.87f);
                var s = Settings.of(n);
                var g = new Grid2D(50, 50, -913.3f, 411.7f, 37.1f, 29.9f);
                float[] ref = GpuNoiseReference.fill2D(s, g), facade = new float[ref.length];
                n.fillGrid2D(s.seed(), facade, 0, g.width(), g.height(), g.originX(), g.originY(), g.stepX(), g.stepY());
                for (int i = 0; i < ref.length; i++) worstNoise = Math.max(worstNoise, Math.abs(ref[i] - facade[i]));
            }
        }
        for (DomainWarpType type : DomainWarpType.values()) {
            for (FractalType mode : new FractalType[] {FractalType.None, FractalType.DomainWarpProgressive, FractalType.DomainWarpIndependent}) {
                var w = new FastNoiseLite(5); w.SetDomainWarpType(type); w.SetFractalType(mode); w.SetDomainWarpAmp(40f); w.SetFrequency(0.011f);
                var ref = new GpuNoiseReference(Settings.of(w));
                for (int i = 0; i < 400; i++) {
                    float[] p = {-990f + 4.93f * i, 777.7f - 3.1f * i};
                    var v = new FastNoiseLite.Vector2(p[0], p[1]);
                    w.DomainWarp(v); ref.warp2D(p);
                    worstWarp = Math.max(worstWarp, Math.max(Math.abs(v.x - p[0]), Math.abs(v.y - p[1])) / 40);
                }
            }
        }
        System.out.printf("reference vs facade, |x| <= 1e3: noise %.3g, warp |dp|/amp %.3g%n", worstNoise, worstWarp);
        assertTrue(worstNoise < 1e-4, "noise " + worstNoise);   // fastnoiselitenouveau SHADERS.md: 5.2e-5
        assertTrue(worstWarp < 1e-4, "warp " + worstWarp);       // 2.6e-5
    }

    @Test void volumeWarpMatchesTheFacadeAtExactlyRepresentableLatticeCoordinates() {
        for (var mode : new FractalType[] {FractalType.None, FractalType.DomainWarpProgressive, FractalType.DomainWarpIndependent}) {
            var warp = new FastNoiseLite(578);
            warp.SetDomainWarpType(DomainWarpType.BasicGrid);
            warp.SetFractalType(mode);
            warp.SetFrequency(1f / 16);
            warp.SetDomainWarpAmp(30f);
            var ref = new GpuNoiseReference(Settings.of(warp));
            for (int i = -101; i <= 101; i++) {
                float[] p = {i * 0.5f, 3 - i * 1.75f, 1 + i * 0.25f};
                var v = new FastNoiseLite.Vector3(p[0], p[1], p[2]);
                warp.DomainWarp(v);
                ref.warp3D(p);
                assertArrayEquals(new float[]{v.x, v.y, v.z}, p);
            }
        }
    }

    @Test void settingsAndGridsAreValidated() {
        int[] w = Settings.of(new FastNoiseLite()).words();
        assertEquals(Settings.of(new FastNoiseLite()), new Settings(w));
        w[5] = 0; int[] w0 = w.clone();
        assertThrows(IllegalArgumentException.class, () -> new Settings(w0));
        int[] w1 = Settings.of(new FastNoiseLite()).words(); w1[2] = 6;
        assertThrows(IllegalArgumentException.class, () -> new Settings(w1));
        int[] w2 = Settings.of(new FastNoiseLite()).words(); w2[1] = Float.floatToRawIntBits(Float.NaN);
        assertThrows(IllegalArgumentException.class, () -> new Settings(w2));
        assertThrows(IllegalArgumentException.class, () -> new Settings(new int[15]));
        assertThrows(IllegalArgumentException.class, () -> new Grid2D(0, 1, 0, 0, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> new Grid2D((1 << 24) + 1, 1, 0, 0, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> new Grid2D(1, 1, Float.POSITIVE_INFINITY, 0, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> new Grid3D(1 << 12, 1 << 12, 1 << 9, 0, 0, 0, 1, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> new Grid3D(1 << 24, 1 << 24, 1 << 16, 0, 0, 0, 1, 1, 1));
        var n = new FastNoiseLite(); n.SetFrequency(1f); n.SetFractalType(FractalType.FBm); n.SetFractalOctaves(8);
        assertThrows(IllegalArgumentException.class, () -> GpuNoise.checkLattice(Settings.of(n), 1e7, "noise"));   // 1e7 * 2^7 * 2 > 2^30
        GpuNoise.checkLattice(Settings.of(n), 1e6, "noise");
    }
}
