package org.dynamisengine.gpu.noise;

import static org.junit.jupiter.api.Assertions.assertTrue;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.TimeUnit;
import org.dynamisengine.gpu.noise.NoiseBenchmarkConfigs.Config;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

/**
 * The CPU baselines on the same grids (opt-in: -Dnoise.benchmark=true): FastNoiseLite's bulk fills, scalar (SIMD off),
 * SIMD (the Vector API module is on surefire's command line; SIMD kernels cover Value, Perlin and OpenSimplex2) and
 * parallel (the SIMD fill on a ForkJoinPool of every core). The warped configuration has no bulk fill in the
 * library, so it is DomainWarp then GetNoise per point, rows split across the pool for the parallel time. Medians
 * after warm-up; results print and go to target/noise-benchmark/cpu.csv.
 */
@EnabledIfSystemProperty(named = "noise.benchmark", matches = "true")
class CpuNoiseBenchmarkTest {
    static final String HEADER = "config,dims,n,samples,scalar_ns,simd_ns,parallel_ns";

    /**
     * FastNoiseLite's SIMD switch (com.cognitivedynamics.noisegen.simd.SimdSupport.setEnabled). Its package is not
     * exported, so tests compiled against the module reach it reflectively; surefire runs on the class path.
     */
    static void simd(boolean on) {
        try {
            Class.forName("com.cognitivedynamics.noisegen.simd.SimdSupport").getMethod("setEnabled", boolean.class).invoke(null, on);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
        if (FastNoiseLite.isSimdActive() != on) throw new IllegalStateException("SIMD did not switch " + (on ? "on" : "off"));
    }

    @Test void throughput() throws Exception {
        simd(true);
        assertTrue(FastNoiseLite.isSimdActive(), "run with --add-modules jdk.incubator.vector (the module's surefire argLine does)");
        int cores = Runtime.getRuntime().availableProcessors();
        System.out.println("noise-bench cpu: " + cores + " cores, SIMD active " + FastNoiseLite.isSimdActive() + ", " + System.getProperty("java.vm.name") + " " + Runtime.version());
        ForkJoinPool pool = new ForkJoinPool(cores);
        try {
            for (Config c : NoiseBenchmarkConfigs.configs()) {
                for (int n : NoiseBenchmarkConfigs.SIZES_2D) run(c, n, false, pool);
                if (c.has3D()) for (int n : NoiseBenchmarkConfigs.SIZES_3D) run(c, n, true, pool);
            }
        } finally {
            simd(true);
            pool.shutdown();
            pool.awaitTermination(1, TimeUnit.MINUTES);
        }
    }

    void run(Config c, int n, boolean threeD, ForkJoinPool pool) {
        long samples = threeD ? (long) n * n * n : (long) n * n;
        float[] dest = new float[(int) samples];
        FastNoiseLite f = c.noise();
        int seed = f.GetSeed();
        double start = -0.5 * n;
        // a 4096^2 scalar FBm-8 fill takes seconds: three timed runs, or a second of runs for small grids
        long budget = 1_000_000_000L;
        double[] t = new double[3];
        for (int mode = 0; mode < 3; mode++) {
            simd(mode > 0);
            final boolean parallel = mode == 2;
            t[mode] = NoiseBenchmarkConfigs.median(() -> {
                long t0 = System.nanoTime();
                if (c.warp() != null) warped(c, n, dest, parallel ? pool : null);
                else if (threeD) {
                    if (parallel) f.fillGrid3D(seed, dest, 0, n, n, n, start, start, start, 1, 1, 1, pool);
                    else f.fillGrid3D(seed, dest, 0, n, n, n, start, start, start, 1, 1, 1);
                } else {
                    if (parallel) f.fillGrid2D(seed, dest, 0, n, n, start, start, 1, 1, pool);
                    else f.fillGrid2D(seed, dest, 0, n, n, start, start, 1, 1);
                }
                return System.nanoTime() - t0;
            }, 3, budget);
        }
        simd(true);
        String dims = threeD ? "3D" : "2D";
        System.out.printf("noise-bench CPU %-26s %s %5d: scalar %10.1f us (%7.2f ns/sample), SIMD %10.1f us, parallel %10.1f us (%7.3f ns/sample)%n",
                c.name(), dims, n, t[0] / 1e3, t[0] / samples, t[1] / 1e3, t[2] / 1e3, t[2] / samples);
        NoiseBenchmarkConfigs.csv("cpu.csv", HEADER, String.join(",", c.name(), dims, "" + n, "" + samples,
                "%.1f".formatted(t[0]), "%.1f".formatted(t[1]), "%.1f".formatted(t[2])));
    }

    /** DomainWarp then GetNoise for every point of an n x n grid, rows split across the pool when it is given. */
    static void warped(Config c, int n, float[] dest, ForkJoinPool pool) {
        float start = -0.5f * n;
        if (pool == null) { warpRows(c.warp(), c.noise(), n, 0, n, start, dest); return; }
        int tasks = Math.min(n, pool.getParallelism() * 4), per = Math.ceilDiv(n, tasks);
        var futures = new java.util.ArrayList<java.util.concurrent.ForkJoinTask<?>>();
        for (int r = 0; r < n; r += per) {
            int from = r, to = Math.min(n, r + per);
            futures.add(pool.submit(() -> warpRows(c.warp(), c.noise(), n, from, to, start, dest)));
        }
        for (var t : futures) t.join();
    }

    static void warpRows(FastNoiseLite warp, FastNoiseLite noise, int n, int from, int to, float start, float[] dest) {
        var v = new FastNoiseLite.Vector2(0, 0);
        for (int j = from; j < to; j++) {
            for (int i = 0; i < n; i++) {
                v.x = start + i; v.y = start + j;
                warp.DomainWarp(v);
                dest[j * n + i] = noise.GetNoise(v.x, v.y);
            }
        }
    }
}
