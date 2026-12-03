package org.dynamisengine.gpu.noise;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import com.cognitivedynamics.noisegen.FastNoiseLite.DomainWarpType;
import com.cognitivedynamics.noisegen.FastNoiseLite.FractalType;
import com.cognitivedynamics.noisegen.FastNoiseLite.NoiseType;
import com.cognitivedynamics.noisegen.graph.NoiseGraph;
import com.cognitivedynamics.noisegen.graph.NoiseNode;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.LongSupplier;
import java.util.concurrent.Executor;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.noise.GpuWorldNoise.Axis;

/** The benchmark's workloads, shared by the GPU and CPU benchmarks, and its timing and output helpers. */
final class NoiseBenchmarkConfigs {
    /** One configuration: the noise facade, and the warp facade for the warped one. */
    record Config(String name, FastNoiseLite noise, FastNoiseLite warp) { }

    static final int GRAPH_SEED = 1337;
    static final int[] GRAPH_TILES = {256, 1024};
    static final int[] GRAPH_VOLUMES = {64, 128};

    static NoiseNode graph() {
        var g = NoiseGraph.create();
        return g.perlin().frequency(0.03125).add(g.value().frequency(0.0625).multiply(0.375)).clamp(-0.75, 0.75);
    }

    static final int[] SLICE_EDGES = {32, 128};

    static List<Config> perlinAndSimplexFbm() {
        return List.of(new Config("Perlin", noise(NoiseType.Perlin, FractalType.None, 1), null),
                new Config("Simplex FBm 4", noise(NoiseType.OpenSimplex2, FractalType.FBm, 4), null));
    }

    /** Two shapes with 262,144 samples each, centered far beyond the FP32 integer range. */
    record WorldGrid(int edge, boolean volume) {
        static final Axis X = new Axis(0x1p40 + 0.375, 0.25);
        static final Axis Y = new Axis(-0x1p41 + 0.125, -0.5);
        static final Axis Z = new Axis(0x1p36, 0.75);
        int samples() { return edge * edge * (volume ? edge : 1); }
        String dimensions() { return volume ? "3D" : "2D"; }

        GpuWorldNoise prepare(GpuDevice device, FastNoiseLite n) {
            return volume ? GpuWorldNoise.prepare3D(device, n, edge, edge, edge, X, Y, Z)
                          : GpuWorldNoise.prepare2D(device, n, edge, edge, X, Y);
        }

        void fill(FastNoiseLite n, float[] out, Executor pool) {
            int seed = n.GetSeed();
            if (volume && pool != null)
                n.fillGrid3D(seed, out, 0, edge, edge, edge, X.origin(), Y.origin(), Z.origin(), X.step(), Y.step(), Z.step(), pool);
            else if (volume)
                n.fillGrid3D(seed, out, 0, edge, edge, edge, X.origin(), Y.origin(), Z.origin(), X.step(), Y.step(), Z.step());
            else if (pool != null)
                n.fillGrid2D(seed, out, 0, edge, edge, X.origin(), Y.origin(), X.step(), Y.step(), pool);
            else
                n.fillGrid2D(seed, out, 0, edge, edge, X.origin(), Y.origin(), X.step(), Y.step());
        }
    }

    static final List<WorldGrid> WORLD_GRIDS = List.of(new WorldGrid(512, false), new WorldGrid(64, true));

    /** Cycle through four fixed-w frames at the same xyz coordinates. */
    static final class FrameClock {
        private int frame;
        float next() { return ((frame++ & 3) - 1) * 0.25f; }
    }

    static List<Config> configs() {
        List<Config> c = new ArrayList<>();
        c.add(new Config("OpenSimplex2", noise(NoiseType.OpenSimplex2, FractalType.None, 1), null));
        c.add(new Config("Perlin", noise(NoiseType.Perlin, FractalType.None, 1), null));
        c.add(new Config("Value", noise(NoiseType.Value, FractalType.None, 1), null));
        c.add(new Config("Cellular", noise(NoiseType.Cellular, FractalType.None, 1), null));
        for (int octaves : new int[] {1, 4, 8}) {
            c.add(new Config("OpenSimplex2 FBm " + octaves, noise(NoiseType.OpenSimplex2, FractalType.FBm, octaves), null));
        }
        var warp = new FastNoiseLite(4321);
        warp.SetDomainWarpType(DomainWarpType.OpenSimplex2);
        warp.SetDomainWarpAmp(30f);
        warp.SetFrequency(0.005f);
        c.add(new Config("Warped OpenSimplex2 FBm 4", noise(NoiseType.OpenSimplex2, FractalType.FBm, 4), warp));
        if (Boolean.getBoolean("noise.benchmark.warpedOnly")) c.removeIf(config -> config.warp() == null);
        return c;
    }

    static FastNoiseLite noise(NoiseType type, FractalType fractal, int octaves) {
        var n = new FastNoiseLite(1337);
        n.SetNoiseType(type);
        n.SetFractalType(fractal);
        n.SetFractalOctaves(octaves);
        n.SetFrequency(0.01f);
        return n;
    }

    /** Edge lengths: 2D grids are n x n, 3D grids n x n x n. The small sizes locate the crossover. */
    static final int[] SIZES_2D = {32, 64, 128, 256, 1024, 2048, 4096};
    static final int[] SIZES_3D = {16, 32, 64, 128, 256};

    static GpuNoise.Grid2D grid2D(int n) { return new GpuNoise.Grid2D(n, n, -0.5f * n, -0.5f * n, 1f, 1f); }
    static GpuNoise.Grid3D grid3D(int n) { return GpuNoise.Grid3D.cube(n, -0.5f * n, -0.5f * n, -0.5f * n); }

    /**
     * The median of timed runs of {@code run} (each returns nanoseconds) after warm-up: warm-up runs until 0.3 s or
     * at least two runs, then at least {@code minRuns} timed runs and until {@code budgetNanos} has passed.
     */
    static double median(LongSupplier run, int minRuns, long budgetNanos) {
        long warmStart = System.nanoTime();
        for (int i = 0; i < 2 || System.nanoTime() - warmStart < 300_000_000L; i++) {
            run.getAsLong();
            if (i >= 50) break;
        }
        List<Long> times = new ArrayList<>();
        long start = System.nanoTime();
        while (times.size() < minRuns || (System.nanoTime() - start < budgetNanos && times.size() < 200)) times.add(run.getAsLong());
        long[] t = times.stream().mapToLong(Long::longValue).toArray();
        Arrays.sort(t);
        return t.length % 2 == 1 ? t[t.length / 2] : (t[t.length / 2 - 1] + t[t.length / 2]) / 2.0;
    }

    /** Appends a CSV line to target/noise-benchmark/{file}, writing the header first. */
    static void csv(String file, String header, String line) {
        try {
            Path p = Path.of("target/noise-benchmark", file);
            Files.createDirectories(p.getParent());
            if (!Files.exists(p)) Files.writeString(p, header + "\n");
            Files.writeString(p, line + "\n", StandardOpenOption.APPEND);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private NoiseBenchmarkConfigs() { }
}
