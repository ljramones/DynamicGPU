package org.dynamisengine.gpu.noise;

import static org.junit.jupiter.api.Assertions.assertTrue;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import com.cognitivedynamics.noisegen.derivatives.NoiseDerivatives;
import com.cognitivedynamics.noisegen.field.FieldSampler;
import com.cognitivedynamics.noisegen.field.NoiseFields;
import java.util.Arrays;
import java.util.function.IntConsumer;
import java.util.stream.IntStream;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.TimeUnit;
import org.dynamisengine.gpu.noise.NoiseBenchmarkConfigs.Config;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

/**
 * The CPU baselines on the same grids (opt-in: -Dnoise.benchmark=true): FastNoiseLite's bulk fills, scalar (SIMD off),
 * SIMD (the Vector API module is on surefire's command line; SIMD kernels cover Value, Perlin and OpenSimplex2) and
 * parallel (the SIMD fill on a ForkJoinPool of every core). The warped configuration has no bulk fill in
 * FastNoiseLite 1.3.0, so it is DomainWarp then GetNoise per point, rows split across the pool for the parallel time. Medians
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

    @Test void analyticGradients() {
        try (var pool = new ForkJoinPool(Runtime.getRuntime().availableProcessors())) {
            for (var c : NoiseBenchmarkConfigs.perlinAndSimplexFbm()) for (boolean volume : new boolean[]{false, true}) {
                int dimensions = volume ? 3 : 2, edge = volume ? 64 : 512, rows = volume ? edge * edge : edge;
                var noise = NoiseDerivatives.snapshot(c.noise());
                float[] a = new float[rows * edge * (dimensions + 1)], b = a.clone();
                IntConsumer single = analyticRow(noise, edge, volume, a), parallel = analyticRow(noise, edge, volume, b);
                double seq = medianFillNanos(() -> IntStream.range(0, rows).forEach(single));
                double par = medianFillNanos(() -> pool.submit(() -> IntStream.range(0, rows).parallel().forEach(parallel)).join());
                assertTrue(Arrays.equals(a, b));
                NoiseBenchmarkConfigs.csv("analytic-cpu.csv", "config,dimensions,edge,samples,sequential_ns,parallel_ns",
                        String.join(",", c.name(), dimensions + "D", "" + edge, "" + (rows * edge),
                                "%.1f".formatted(seq), "%.1f".formatted(par)));
            }
        }
    }

    private static IntConsumer analyticRow(NoiseDerivatives noise, int edge, boolean volume, float[] out) {
        int channels = volume ? 4 : 3, half = edge / 2;
        return row -> {
            int y = row % edge - half, z = row / edge - half;
            for (int i = 0, off = row * edge * channels; i < edge; i++, off += channels) {
                if (volume) noise.getNoiseWithGradient3D(i - half, y, z, out, off);
                else noise.getNoiseWithGradient2D(i - half, y, out, off);
            }
        };
    }

    @Test void largeWorld() {
        try (var pool = new ForkJoinPool(Runtime.getRuntime().availableProcessors())) {
            for (var c : NoiseBenchmarkConfigs.perlinAndSimplexFbm()) for (var g : NoiseBenchmarkConfigs.WORLD_GRIDS) {
                float[] a = new float[g.samples()], b = new float[g.samples()];
                double seq = medianFillNanos(() -> g.fill(c.noise(), a, null));
                double par = medianFillNanos(() -> g.fill(c.noise(), b, pool));
                assertTrue(Arrays.equals(a, b));
                NoiseBenchmarkConfigs.csv("world-cpu.csv", "config,dimensions,edge,samples,sequential_ns,parallel_ns",
                        String.join(",", c.name(), g.dimensions(), "" + g.edge(), "" + g.samples(),
                                "%.1f".formatted(seq), "%.1f".formatted(par)));
            }
        }
    }

    @Test void animatedSlices() {
        try (var pool = new ForkJoinPool(Runtime.getRuntime().availableProcessors())) {
            for (var c : NoiseBenchmarkConfigs.perlinAndSimplexFbm()) for (int n : NoiseBenchmarkConfigs.SLICE_EDGES) {
                var noise = c.noise();
                var grid = NoiseBenchmarkConfigs.grid3D(n);
                float[] dest = new float[(int) grid.count()];
                var single = new NoiseBenchmarkConfigs.FrameClock();
                var parallel = new NoiseBenchmarkConfigs.FrameClock();
                double seq = medianFillNanos(() -> noise.fillGrid4D(dest, 0, n, n, n, grid.originX(), grid.originY(),
                        grid.originZ(), single.next(), 1, 1, 1));
                double par = medianFillNanos(() -> noise.fillGrid4D(noise.GetSeed(), dest, 0, n, n, n, grid.originX(),
                        grid.originY(), grid.originZ(), parallel.next(), 1, 1, 1, pool));
                NoiseBenchmarkConfigs.csv("slice4d-cpu.csv", "config,edge,samples,sequential_ns,parallel_ns",
                        String.join(",", c.name(), "" + n, "" + dest.length, "%.1f".formatted(seq), "%.1f".formatted(par)));
            }
        }
    }

    @Test void compiledGraph() {
        var graph = NoiseBenchmarkConfigs.graph();
        var tile = NoiseFields.of2D(graph, NoiseBenchmarkConfigs.GRAPH_SEED);
        var volume = NoiseFields.of3D(graph, NoiseBenchmarkConfigs.GRAPH_SEED);
        try (var pool = new ForkJoinPool(Runtime.getRuntime().availableProcessors())) {
            for (int n : NoiseBenchmarkConfigs.GRAPH_TILES) {
                var g = NoiseBenchmarkConfigs.grid2D(n);
                float[] single = new float[(int) g.count()], parallel = single.clone();
                graphRow("2D", n, single, parallel,
                        () -> FieldSampler.fillGrid2D(tile, single, 0, n, n, g.originX(), g.originY(), 1, 1),
                        () -> FieldSampler.fillGrid2D(tile, parallel, 0, n, n, g.originX(), g.originY(), 1, 1, pool));
            }
            for (int n : NoiseBenchmarkConfigs.GRAPH_VOLUMES) {
                var g = NoiseBenchmarkConfigs.grid3D(n);
                float[] single = new float[(int) g.count()], parallel = single.clone();
                graphRow("3D", n, single, parallel,
                        () -> FieldSampler.fillGrid3D(volume, single, 0, n, n, n, g.originX(), g.originY(), g.originZ(), 1, 1, 1),
                        () -> FieldSampler.fillGrid3D(volume, parallel, 0, n, n, n, g.originX(), g.originY(), g.originZ(), 1, 1, 1, pool));
            }
        }
    }

    private static void graphRow(String dims, int n, float[] single, float[] parallel, Runnable one, Runnable many) {
        double seq = medianFillNanos(one), par = medianFillNanos(many);
        assertTrue(Arrays.equals(single, parallel));
        NoiseBenchmarkConfigs.csv("graph-cpu.csv", "dimensions,edge,samples,sequential_ns,parallel_ns",
                String.join(",", dims, "" + n, "" + single.length, "%.1f".formatted(seq), "%.1f".formatted(par)));
    }

    private static double medianFillNanos(Runnable fill) {
        return NoiseBenchmarkConfigs.median(() -> {
            long start = System.nanoTime();
            fill.run();
            return System.nanoTime() - start;
        }, 9, 700_000_000L);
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
                for (int n : NoiseBenchmarkConfigs.SIZES_3D) run(c, n, true, pool);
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
                if (c.warp() != null) warped(c, n, threeD, dest, parallel ? pool : null);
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

    /** DomainWarp then GetNoise for every point of a square or cube, rows split across the pool when it is given. */
    static void warped(Config c, int n, boolean volume, float[] dest, ForkJoinPool pool) {
        float start = -0.5f * n;
        int rows = volume ? n * n : n;
        if (pool == null) { warpRows(c.warp(), c.noise(), volume, n, 0, rows, start, dest); return; }
        int tasks = Math.min(rows, pool.getParallelism() * 4), per = Math.ceilDiv(rows, tasks);
        var futures = new java.util.ArrayList<java.util.concurrent.ForkJoinTask<?>>();
        for (int r = 0; r < rows; r += per) {
            int from = r, to = Math.min(rows, r + per);
            futures.add(pool.submit(() -> warpRows(c.warp(), c.noise(), volume, n, from, to, start, dest)));
        }
        for (var t : futures) t.join();
    }

    static void warpRows(FastNoiseLite warp, FastNoiseLite noise, boolean volume, int n, int from, int to, float start, float[] dest) {
        if (volume) {
            var point = new FastNoiseLite.Vector3(0, 0, 0);
            for (int row = from; row < to; row++) {
                for (int x = 0; x < n; x++) {
                    point.x = start + x;
                    point.y = start + row % n;
                    point.z = start + row / n;
                    warp.DomainWarp(point);
                    dest[row * n + x] = noise.GetNoise(point.x, point.y, point.z);
                }
            }
            return;
        }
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
