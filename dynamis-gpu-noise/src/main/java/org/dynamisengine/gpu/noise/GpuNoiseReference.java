package org.dynamisengine.gpu.noise;

import com.cognitivedynamics.noisegen.NoiseGradients;
import com.cognitivedynamics.noisegen.NoiseTypes;
import com.cognitivedynamics.noisegen.generators.CellularNoiseGen;
import com.cognitivedynamics.noisegen.generators.NoiseGenerator;
import com.cognitivedynamics.noisegen.generators.PerlinNoiseGen;
import com.cognitivedynamics.noisegen.generators.SimplexNoiseGen;
import com.cognitivedynamics.noisegen.generators.ValueNoiseGen;
import org.dynamisengine.gpu.noise.GpuNoise.Grid2D;
import org.dynamisengine.gpu.noise.GpuNoise.Grid3D;
import org.dynamisengine.gpu.noise.GpuNoise.Settings;

/**
 * The CPU twin of {@link GpuNoise}: the kernels' float coordinate pipeline (grid coordinates, frequency, 2D skew, 3D
 * rotation, fractal octaves and the 2D domain warp, each operation in Java float arithmetic in the Slang module's
 * order) around FastNoiseLite's own lattice-space generators ({@code SimplexNoiseGen}, {@code CellularNoiseGen},
 * ...). Java rounds every float operation as written, so where the device's division and square root are correctly
 * rounded the GPU gives these bits (see {@link GpuNoise#tolerance}).
 * <p>
 * This is not the facade: {@code FastNoiseLite} keeps world coordinates in double until it reaches the lattice, so it
 * differs from both by the float coordinate rounding times the field's slope. Where that rounding vanishes (power of
 * two frequencies and lacunarity, exactly representable coordinates, no 2D skew or 3D rotation) the two agree bit for
 * bit, which this module's tests check.
 */
public final class GpuNoiseReference {
    // The Slang module's constants, by bits (fastnoiselite.slang)
    static final float F2_NOISE = Float.intBitsToFloat(0x3ebb67af);
    static final float F2_WARP = Float.intBitsToFloat(0x3ebb67ae);
    static final float ROT_S2 = Float.intBitsToFloat(0xbe58658c);
    static final float ROT_R3 = Float.intBitsToFloat(0x3f13cd3a);
    static final float TWO_THIRDS = Float.intBitsToFloat(0x3f2aaaab);
    static final float G2 = Float.intBitsToFloat(0x3e58658c);
    static final float G2_MINUS_1 = Float.intBitsToFloat(0xbf49e69d);
    static final float TWO_G2_MINUS_1 = Float.intBitsToFloat(0xbf13cd3a);
    static final float SIMPLEX_C_T = Float.intBitsToFloat(0x4049e69d);
    static final float SIMPLEX_C_K = Float.intBitsToFloat(0xbf2aaaaa);
    static final float WARP_AMP_OPENSIMPLEX2_2D = Float.intBitsToFloat(0x4219227f);
    static final int PRIME_X = 501125321, PRIME_Y = 1136930381, HASH_MULTIPLIER = 0x27d4eb2d;

    private static final int FBM = 1, RIDGED = 2, PINGPONG = 3, WARP_PROGRESSIVE = 4, WARP_INDEPENDENT = 5, HYBRID = 7;

    private final Settings s;
    private final int[] w;
    private final NoiseGenerator generator;

    /** The reference for {@code settings}. */
    public GpuNoiseReference(Settings settings) {
        this.s = settings;
        this.w = settings.words();
        this.generator = switch (settings.noiseType()) {
            case OpenSimplex2 -> new SimplexNoiseGen(false);
            case OpenSimplex2S -> new SimplexNoiseGen(true);
            case Cellular -> new CellularNoiseGen(NoiseTypes.CellularDistanceFunction.valueOf(settings.cellularDistanceFunction().name()),
                    NoiseTypes.CellularReturnType.valueOf(settings.cellularReturnType().name()), settings.cellularJitter());
            case Perlin -> new PerlinNoiseGen();
            case ValueCubic -> new ValueNoiseGen(true);
            case Value -> new ValueNoiseGen(false);
        };
    }

    /** {@link GpuNoise#fill2D} on the CPU. */
    public static float[] fill2D(Settings settings, Grid2D g) {
        var r = new GpuNoiseReference(settings);
        float[] out = new float[Math.toIntExact(g.count())];
        for (int j = 0, k = 0; j < g.height(); j++) {
            float y = g.y(j);
            for (int i = 0; i < g.width(); i++) out[k++] = r.noise2D(r.s.seed(), g.x(i), y);
        }
        return out;
    }

    /** {@link GpuNoise#fill3D} on the CPU. */
    public static float[] fill3D(Settings settings, Grid3D g) {
        var r = new GpuNoiseReference(settings);
        float[] out = new float[Math.toIntExact(g.count())];
        int k = 0;
        for (int c = 0; c < g.depth(); c++) {
            float z = g.z(c);
            for (int j = 0; j < g.height(); j++) {
                float y = g.y(j);
                for (int i = 0; i < g.width(); i++) out[k++] = r.noise3D(r.s.seed(), g.x(i), y, z);
            }
        }
        return out;
    }

    /** The warped fill of {@link GpuNoise#createWarped} on the CPU. */
    public static float[] fillWarped2D(Settings warp, Settings noise, Grid2D g) {
        var wr = new GpuNoiseReference(warp);
        var r = new GpuNoiseReference(noise);
        float[] out = new float[Math.toIntExact(g.count())];
        float[] p = new float[2];
        for (int j = 0, k = 0; j < g.height(); j++) {
            for (int i = 0; i < g.width(); i++) {
                p[0] = g.x(i); p[1] = g.y(j);
                wr.warp2D(p);
                out[k++] = r.noise2D(r.s.seed(), p[0], p[1]);
            }
        }
        return out;
    }

    /** {@code fnlGetNoiseWithSeed2D}: 2D noise at world coordinates. */
    public float noise2D(int seed, float x, float y) {
        x *= s.frequency();
        y *= s.frequency();
        if (w[2] <= 1) {   // OpenSimplex2, OpenSimplex2S
            float t = (x + y) * F2_NOISE;
            x += t;
            y += t;
        }
        return s.noiseFractal() ? fractal(2, seed, x, y, 0) : generator.single2D(seed, x, y);
    }

    /** {@code fnlGetNoiseWithSeed3D}: 3D noise at world coordinates. */
    public float noise3D(int seed, float x, float y, float z) {
        x *= s.frequency();
        y *= s.frequency();
        z *= s.frequency();
        switch (transformType3D(w[3], w[2] <= 1)) {
            case 1 -> {
                float xy = x + y;
                float s2 = xy * ROT_S2;
                z *= ROT_R3;
                x += s2 - z;
                y = y + s2 - z;
                z += xy * ROT_R3;
            }
            case 2 -> {
                float xz = x + z;
                float s2 = xz * ROT_S2;
                y *= ROT_R3;
                x += s2 - y;
                z += s2 - y;
                y += xz * ROT_R3;
            }
            case 3 -> {
                float r = (x + y + z) * TWO_THIRDS;
                x = r - x;
                y = r - y;
                z = r - z;
            }
            default -> { }
        }
        return s.noiseFractal() ? fractal(3, seed, x, y, z) : generator.single3D(seed, x, y, z);
    }

    private static int transformType3D(int rotation, boolean openSimplex) {
        if (rotation == 1) return 1;
        if (rotation == 2) return 2;
        return openSimplex ? 3 : 0;
    }

    private float single(int dims, int seed, float x, float y, float z) {
        return dims == 2 ? generator.single2D(seed, x, y) : generator.single3D(seed, x, y, z);
    }

    /** {@code fnlFractalBounding} */
    static float fractalBounding(float gain, int octaves) {
        float g = gain < 0 ? -gain : gain;
        float amp = g;
        float ampFractal = 1.0f;
        for (int i = 1; i < octaves; i++) {
            ampFractal += amp;
            amp *= g;
        }
        return 1 / ampFractal;
    }

    static float lerp(float a, float b, float t) { return a + t * (b - a); }

    static float pingPong(float t) {
        t -= (float) ((int) (t * 0.5f) * 2);
        return t < 1 ? t : 2 - t;
    }

    /** {@code fnlFractal2D} and {@code fnlFractal3D}. */
    private float fractal(int dims, int seed, float x, float y, float z) {
        int type = w[4], octaves = s.octaves();
        float gain = s.gain(), lacunarity = s.lacunarity();
        if (type == HYBRID) {
            float sum = single(dims, seed, x, y, z) + 1;
            seed++;
            float weight = sum;
            float amplitude = gain;
            float scale = lacunarity;
            for (int i = 1; i < octaves; i++) {
                weight = Math.min(weight, 1.0f);
                float signal = (single(dims, seed, x * scale, y * scale, z * scale) + 1) * amplitude;
                seed++;
                sum += weight * signal;
                weight *= signal;
                amplitude *= gain;
                scale *= lacunarity;
            }
            return sum * fractalBounding(gain, octaves) - 1;
        }
        float sum = 0;
        float amplitude = fractalBounding(gain, octaves);
        float scale = 1;
        for (int i = 0; i < octaves; i++) {
            float value = single(dims, seed, x * scale, y * scale, z * scale);
            float weight;
            if (type == FBM) {
                float v = value + 1;
                weight = (dims == 2 ? (v < 2.0f ? v : 2.0f) : v) * 0.5f;   // fnlFastMin clamps in 2D only
            } else if (type == RIDGED) {
                weight = 1 - Math.abs(value);
                value = 1 - 2 * Math.abs(value);
            } else if (type == PINGPONG) {
                weight = pingPong((value + 1) * s.pingPongStrength());
                value = (weight - 0.5f) * 2;
            } else {   // Billow
                weight = Math.abs(value);
                value = weight * 2 - 1;
            }
            seed++;
            sum += value * amplitude;
            amplitude *= lerp(1, weight, s.weightedStrength());
            amplitude *= gain;
            scale *= lacunarity;
        }
        return sum;
    }

    // ---- 2D domain warp (fnlDomainWarp2D and the functions it calls) ----

    /** {@code fnlDomainWarp2D}: warps {@code p} (x, y) in place with this reference's settings. */
    public void warp2D(float[] p) {
        int seed = s.seed();
        float amp = s.domainWarpAmp() * fractalBounding(s.gain(), s.octaves());
        float freq = s.frequency();
        int type = w[4];
        if (type == WARP_PROGRESSIVE) {
            for (int i = 0; i < s.octaves(); i++) {
                float qx = p[0], qy = p[1];
                if (skews()) { float t = (qx + qy) * F2_WARP; qx += t; qy += t; }
                displace(p, seed, amp, freq, qx, qy);
                seed++;
                amp *= s.gain();
                freq *= s.lacunarity();
            }
        } else if (type == WARP_INDEPENDENT) {
            float qx = p[0], qy = p[1];
            if (skews()) { float t = (qx + qy) * F2_WARP; qx += t; qy += t; }
            for (int i = 0; i < s.octaves(); i++) {
                displace(p, seed, amp, freq, qx, qy);
                seed++;
                amp *= s.gain();
                freq *= s.lacunarity();
            }
        } else {
            float qx = p[0], qy = p[1];
            if (skews()) { float t = (qx + qy) * F2_WARP; qx += t; qy += t; }
            displace(p, seed, amp, freq, qx, qy);
        }
    }

    private boolean skews() { return w[13] <= 1; }

    /** {@code p += fnlDoSingleDomainWarp2D(...)} */
    private void displace(float[] p, int seed, float amp, float freq, float x, float y) {
        float[] d = switch (w[13]) {
            case 0 -> simplexGradientWarp(seed, amp * WARP_AMP_OPENSIMPLEX2_2D, freq, x, y, false);
            case 1 -> simplexGradientWarp(seed, amp * 16.0f, freq, x, y, true);
            default -> basicGridWarp(seed, amp, freq, x, y);
        };
        p[0] += d[0];
        p[1] += d[1];
    }

    static int hash2(int seed, int xPrimed, int yPrimed) { return (seed ^ xPrimed ^ yPrimed) * HASH_MULTIPLIER; }

    static float hermite(float t) { return t * t * (3 - 2 * t); }

    static float[] basicGridWarp(int seed, float warpAmp, float frequency, float x, float y) {
        float xf = x * frequency;
        float yf = y * frequency;
        float cellX = (float) Math.floor(xf);
        int x0 = (int) cellX;
        float cellY = (float) Math.floor(yf);
        int y0 = (int) cellY;
        float xs = hermite(xf - cellX);
        float ys = hermite(yf - cellY);
        x0 *= PRIME_X;
        y0 *= PRIME_Y;
        int x1 = x0 + PRIME_X;
        int y1 = y0 + PRIME_Y;
        int hash0 = hash2(seed, x0, y0) & (255 << 1);
        int hash1 = hash2(seed, x1, y0) & (255 << 1);
        float lx0x = lerp(rv(hash0), rv(hash1), xs);
        float ly0x = lerp(rv(hash0 | 1), rv(hash1 | 1), xs);
        hash0 = hash2(seed, x0, y1) & (255 << 1);
        hash1 = hash2(seed, x1, y1) & (255 << 1);
        float lx1x = lerp(rv(hash0), rv(hash1), xs);
        float ly1x = lerp(rv(hash0 | 1), rv(hash1 | 1), xs);
        return new float[] {lerp(lx0x, lx1x, ys) * warpAmp, lerp(ly0x, ly1x, ys) * warpAmp};
    }

    private static float rv(int i) { return NoiseGradients.randomVector2D(i); }

    /** {@code fnlWarpVertex2D}, accumulated into {@code v} with weight {@code k}. */
    private static void vertex(float[] v, float k, int seed, int i, int j, float x, float y, boolean outGradOnly) {
        float ox, oy;
        if (outGradOnly) {
            int hash = hash2(seed, i, j) & (255 << 1);
            ox = rv(hash);
            oy = rv(hash | 1);
        } else {
            int hash = hash2(seed, i, j);
            int index1 = hash & (127 << 1);
            int index2 = (hash >> 7) & (255 << 1);
            float xg = NoiseGradients.gradient2D(index1);
            float yg = NoiseGradients.gradient2D(index1 | 1);
            float value = x * xg + y * yg;
            ox = value * rv(index2);
            oy = value * rv(index2 | 1);
        }
        v[0] += k * ox;
        v[1] += k * oy;
    }

    static float[] simplexGradientWarp(int seed, float warpAmp, float frequency, float x, float y, boolean outGradOnly) {
        x *= frequency;
        y *= frequency;
        float cellI = (float) Math.floor(x);
        int i = (int) cellI;
        float cellJ = (float) Math.floor(y);
        int j = (int) cellJ;
        float xi = x - cellI;
        float yi = y - cellJ;
        float t = (xi + yi) * G2;
        float x0 = xi - t;
        float y0 = yi - t;
        i *= PRIME_X;
        j *= PRIME_Y;
        float[] v = new float[2];
        float a = 0.5f - x0 * x0 - y0 * y0;
        if (a > 0) vertex(v, (a * a) * (a * a), seed, i, j, x0, y0, outGradOnly);
        float c = SIMPLEX_C_T * t + (SIMPLEX_C_K + a);
        if (c > 0) {
            float x2 = x0 + TWO_G2_MINUS_1;
            float y2 = y0 + TWO_G2_MINUS_1;
            vertex(v, (c * c) * (c * c), seed, i + PRIME_X, j + PRIME_Y, x2, y2, outGradOnly);
        }
        if (y0 > x0) {
            float x1 = x0 + G2;
            float y1 = y0 + G2_MINUS_1;
            float b = 0.5f - x1 * x1 - y1 * y1;
            if (b > 0) vertex(v, (b * b) * (b * b), seed, i, j + PRIME_Y, x1, y1, outGradOnly);
        } else {
            float x1 = x0 + G2_MINUS_1;
            float y1 = y0 + G2;
            float b = 0.5f - x1 * x1 - y1 * y1;
            if (b > 0) vertex(v, (b * b) * (b * b), seed, i + PRIME_X, j, x1, y1, outGradOnly);
        }
        return new float[] {v[0] * warpAmp, v[1] * warpAmp};
    }
}
