package org.dynamisengine.gpu.noise;

import static org.junit.jupiter.api.Assertions.assertTrue;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.EnumSet;
import java.util.function.Consumer;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.noise.NoiseBenchmarkConfigs.Config;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/**
 * GPU throughput of GpuNoise (opt-in: -Dnoise.benchmark=true on a hardware run). For each configuration and grid:
 * <ul>
 * <li><b>kernel:</b> GPU time per fill ({@code GpuSubmission.gpuTime()}) over back-to-back fills in one submission of
 * at least 20 ms, the median of five rounds after a warm-up round;</li>
 * <li><b>resident:</b> wall time of one fill into a device buffer, from encoding to completion (results stay on the
 * GPU);</li>
 * <li><b>read-back:</b> wall time of {@code GpuNoise.fill2D/fill3D} into a {@code float[]}: encode, submit, wait and
 * copy out of a mapped shared buffer.</li>
 * </ul>
 * Wall times are medians after warm-up. Results print and go to target/noise-benchmark/gpu-BACKEND.csv.
 */
abstract class GpuNoiseBenchmark {
    protected abstract GpuProvider provider();
    GpuDevice device;
    static final Duration WAIT = Duration.ofMinutes(2);
    static final String HEADER = "backend,config,dims,n,samples,kernel_ns,resident_ns,readback_ns";

    @BeforeEach void open() { device = provider().adapters().getFirst().open(); }
    @AfterEach void close() { device.close(); }

    GpuBuffer buffer(long floats) {
        return device.allocate(new BufferDescriptor(4 * floats, EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE, BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
    }

    /** GPU nanoseconds per fill: rounds of back-to-back fills, each round at least 20 ms of GPU time. */
    double kernelNanos(Consumer<GpuCommandEncoder> fill) {
        int reps = 1;
        double[] rounds = new double[5];
        for (int accepted = -1; accepted < rounds.length; ) {   // round -1 warms the clocks once the size is right
            long gpu;
            try (var e = device.encoder()) {
                for (int i = 0; i < reps; i++) fill.accept(e);
                try (var sub = device.queue().submit(e)) {
                    assertTrue(sub.await(WAIT));
                    gpu = sub.gpuTime().orElseThrow().toNanos();
                }
            }
            if (gpu < 20_000_000L && reps < 4096) {
                reps = (int) Math.min(4096, Math.ceil(reps * Math.min(8.0, 24_000_000.0 / Math.max(1, gpu))));
                continue;
            }
            if (accepted >= 0) rounds[accepted] = (double) gpu / reps;
            accepted++;
        }
        java.util.Arrays.sort(rounds);
        return rounds[rounds.length / 2];
    }

    double residentNanos(Consumer<GpuCommandEncoder> fill) {
        return NoiseBenchmarkConfigs.median(() -> {
            long t0 = System.nanoTime();
            try (var e = device.encoder()) {
                fill.accept(e);
                try (var sub = device.queue().submit(e)) { assertTrue(sub.await(WAIT)); }
            }
            return System.nanoTime() - t0;
        }, 7, 300_000_000L);
    }

    void report(String config, String dims, int n, long samples, double kernel, double resident, double readback) {
        String backend = device.adapter().backend().toString();
        System.out.printf("noise-bench %s %-26s %s %5d^%s %10d samples: kernel %10.1f us (%7.3f ns/sample, %8.1f Msamples/s), "
                        + "resident %10.1f us, read-back %10.1f us%n", backend, config, dims, n, dims.equals("2D") ? "2" : "3",
                samples, kernel / 1e3, kernel / samples, samples / kernel * 1e3, resident / 1e3, readback / 1e3);
        NoiseBenchmarkConfigs.csv("gpu-" + backend + ".csv", HEADER,
                String.join(",", backend, config, dims, "" + n, "" + samples, "%.1f".formatted(kernel), "%.1f".formatted(resident), "%.1f".formatted(readback)));
    }

    /** Same point count and output bytes for analytic sampling and scalar fill plus sampled-grid slopes. */
    @Test void analyticGradients() {
        String backend = device.adapter().backend().toString();
        for (var c : NoiseBenchmarkConfigs.perlinAndSimplexFbm()) for (boolean volume : new boolean[]{false, true}) {
            int edge = volume ? 64 : 512, count = 262144, dimensions = volume ? 3 : 2;
            var tile = NoiseBenchmarkConfigs.grid2D(edge);
            var grid = NoiseBenchmarkConfigs.grid3D(edge);
            try (var gpu = GpuNoise.create(device, c.noise()); var op = new GpuGridDerivatives(device);
                 var packed = buffer((long) count * (1 + dimensions)); var field = buffer(count);
                 var slopes = buffer((long) count * dimensions)) {
                Consumer<GpuCommandEncoder> fused = e -> {
                    if (volume) gpu.encodeWithGradient3D(e, grid, packed, 0);
                    else gpu.encodeWithGradient2D(e, tile, packed, 0);
                };
                Consumer<GpuCommandEncoder> sampled = e -> {
                    if (volume) {
                        gpu.encode3D(e, grid, field, 0);
                        op.encodeGradients3D(e, grid, field, 0, slopes, 0);
                    } else {
                        gpu.encode2D(e, tile, field, 0);
                        op.encodeGradients2D(e, tile, field, 0, slopes, 0);
                    }
                };
                double fusedGpu = kernelNanos(fused), sampledGpu = kernelNanos(sampled);
                double fusedWall = residentNanos(fused), sampledWall = residentNanos(sampled);
                NoiseBenchmarkConfigs.csv("analytic-" + backend + ".csv",
                        "config,dimensions,edge,samples,analytic_gpu_ns,two_pass_gpu_ns,analytic_resident_ns,two_pass_resident_ns",
                        String.join(",", c.name(), dimensions + "D", "" + edge, "" + count,
                                "%.1f".formatted(fusedGpu), "%.1f".formatted(sampledGpu),
                                "%.1f".formatted(fusedWall), "%.1f".formatted(sampledWall)));
            }
        }
    }

    /** Gradient/normal postprocessing of a preloaded scalar field. */
    @Test void gridDerivatives() {
        var noise = new FastNoiseLite(1337);
        try (var op = new GpuGridDerivatives(device)) {
            for (int n : new int[]{256, 1024}) {
                var g = new GpuNoise.Grid2D(n, n, 0, 0, 1, 1);
                float[] field = new float[n * n];
                noise.fillGrid2D(field, 0, n, n, 0, 0, 1, 1);
                try (var src = buffer(field.length)) {
                    upload(src, field);
                    measureDerivative("gradients2D", n, field.length, 2, (e, b) -> op.encodeGradients2D(e, g, src, 0, b, 0));
                    measureDerivative("heightNormals2D", n, field.length, 3, (e, b) -> op.encodeHeightNormals2D(e, g, 16, src, 0, b, 0));
                }
            }
            for (int n : new int[]{64, 128}) {
                var g = GpuNoise.Grid3D.cube(n, 0, 0, 0);
                float[] field = new float[n * n * n];
                noise.fillGrid3D(field, 0, n, n, n, 0, 0, 0, 1, 1, 1);
                try (var src = buffer(field.length)) {
                    upload(src, field);
                    measureDerivative("gradients3D", n, field.length, 3, (e, b) -> op.encodeGradients3D(e, g, src, 0, b, 0));
                    measureDerivative("surfaceNormals3D", n, field.length, 3, (e, b) -> op.encodeSurfaceNormals3D(e, g, src, 0, b, 0));
                }
            }
        }
    }

    private void upload(GpuBuffer src, float[] field) {
        var bytes = ByteBuffer.allocate(field.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asFloatBuffer().put(field);
        try (var encoder = device.encoder()) {
            encoder.upload(src, bytes.array());
            try (var sub = device.queue().submit(encoder)) { assertTrue(sub.await(WAIT)); }
        }
    }

    private void measureDerivative(String name, int n, int points, int components,
                                   java.util.function.BiConsumer<GpuCommandEncoder, GpuBuffer> encode) {
        try (var out = buffer((long) points * components)) {
            Consumer<GpuCommandEncoder> fill = e -> encode.accept(e, out);
            double kernel = kernelNanos(fill), resident = residentNanos(fill);
            float[] host = new float[points * components];
            double readback = NoiseBenchmarkConfigs.median(() -> {
                long start = System.nanoTime();
                try (var e = device.encoder()) {
                    fill.accept(e);
                    var download = e.download(out);
                    try (var sub = device.queue().submit(e)) { assertTrue(sub.await(WAIT)); }
                    ByteBuffer.wrap(download.bytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(host);
                }
                return System.nanoTime() - start;
            }, 7, 300_000_000L);
            String backend = device.adapter().backend().toString();
            NoiseBenchmarkConfigs.csv("derivatives-" + backend + ".csv",
                    "backend,operation,edge,points,kernel_ns,resident_ns,readback_ns",
                    String.join(",", backend, name, "" + n, "" + points, "%.1f".formatted(kernel),
                            "%.1f".formatted(resident), "%.1f".formatted(readback)));
        }
    }

    @Test void largeWorld() {
        String backend = device.adapter().backend().toString();
        for (var c : NoiseBenchmarkConfigs.perlinAndSimplexFbm()) for (var g : NoiseBenchmarkConfigs.WORLD_GRIDS) {
            int seed = c.noise().GetSeed();
            float[] dest = new float[g.samples()];
            double setup = NoiseBenchmarkConfigs.median(() -> {
                long start = System.nanoTime();
                try (var window = g.prepare(device, c.noise())) { return System.nanoTime() - start; }
            }, 7, 300_000_000L);
            double oneShot = NoiseBenchmarkConfigs.median(() -> {
                long start = System.nanoTime();
                try (var window = g.prepare(device, c.noise())) { window.fill(seed, dest, 0); }
                return System.nanoTime() - start;
            }, 7, 300_000_000L);
            try (var window = g.prepare(device, c.noise()); var out = buffer(window.count())) {
                Consumer<GpuCommandEncoder> encode = e -> window.encode(e, seed, out, 0);
                double kernel = kernelNanos(encode), resident = residentNanos(encode);
                double readback = NoiseBenchmarkConfigs.median(() -> {
                    long start = System.nanoTime();
                    window.fill(seed, dest, 0);
                    return System.nanoTime() - start;
                }, 7, 300_000_000L);
                NoiseBenchmarkConfigs.csv("world-" + backend + ".csv",
                        "backend,config,dimensions,edge,samples,coordinate_bytes,prepare_ns,kernel_ns,resident_ns,readback_ns,one_shot_ns",
                        String.join(",", backend, c.name(), g.dimensions(), "" + g.edge(), "" + g.samples(),
                                "" + window.coordinateBytes(), "%.1f".formatted(setup), "%.1f".formatted(kernel),
                                "%.1f".formatted(resident), "%.1f".formatted(readback), "%.1f".formatted(oneShot)));
            }
        }
    }

    @Test void animatedSlices() {
        var backend = device.adapter().backend().toString();
        for (var c : NoiseBenchmarkConfigs.perlinAndSimplexFbm()) {
            try (var gpu = GpuNoise.create(device, c.noise())) {
                for (int n : NoiseBenchmarkConfigs.SLICE_EDGES) {
                    var grid = NoiseBenchmarkConfigs.grid3D(n);
                    float[] dest = new float[(int) grid.count()];
                    var clock = new NoiseBenchmarkConfigs.FrameClock();
                    try (var out = buffer(grid.count())) {
                        Consumer<GpuCommandEncoder> encode = e -> gpu.encode4D(e, grid, clock.next(), out, 0);
                        double kernel = kernelNanos(encode), resident = residentNanos(encode);
                        double readback = NoiseBenchmarkConfigs.median(() -> {
                            long start = System.nanoTime();
                            gpu.fill4D(grid, clock.next(), dest, 0);
                            return System.nanoTime() - start;
                        }, 7, 300_000_000L);
                        NoiseBenchmarkConfigs.csv("slice4d-" + backend + ".csv",
                                "backend,config,edge,samples,kernel_ns,resident_ns,readback_ns",
                                String.join(",", backend, c.name(), "" + n, "" + dest.length, "%.1f".formatted(kernel),
                                        "%.1f".formatted(resident), "%.1f".formatted(readback)));
                    }
                }
            }
        }
    }

    @Test void compiledGraph() {
        int seed = NoiseBenchmarkConfigs.GRAPH_SEED;
        try (var graph = GpuNoiseGraph.compile(device, NoiseBenchmarkConfigs.graph())) {
            for (int n : NoiseBenchmarkConfigs.GRAPH_TILES) {
                var grid = NoiseBenchmarkConfigs.grid2D(n);
                try (var out = buffer(grid.count())) {
                    float[] dest = new float[(int) grid.count()];
                    measureGraph("2D", n, dest.length, e -> graph.encode2D(e, seed, grid, out, 0),
                            () -> graph.fill2D(seed, grid, dest, 0));
                }
            }
            for (int n : NoiseBenchmarkConfigs.GRAPH_VOLUMES) {
                var grid = NoiseBenchmarkConfigs.grid3D(n);
                try (var out = buffer(grid.count())) {
                    float[] dest = new float[(int) grid.count()];
                    measureGraph("3D", n, dest.length, e -> graph.encode3D(e, seed, grid, out, 0),
                            () -> graph.fill3D(seed, grid, dest, 0));
                }
            }
        }
    }

    private void measureGraph(String dims, int n, int samples, Consumer<GpuCommandEncoder> encode, Runnable read) {
        double kernel = kernelNanos(encode), resident = residentNanos(encode);
        double readback = NoiseBenchmarkConfigs.median(() -> {
            long start = System.nanoTime();
            read.run();
            return System.nanoTime() - start;
        }, 7, 300_000_000L);
        String backend = device.adapter().backend().toString();
        NoiseBenchmarkConfigs.csv("graph-" + backend + ".csv", "backend,dimensions,edge,samples,kernel_ns,resident_ns,readback_ns",
                String.join(",", backend, dims, "" + n, "" + samples, "%.1f".formatted(kernel),
                        "%.1f".formatted(resident), "%.1f".formatted(readback)));
    }

    @Test void throughput() {
        System.out.println("noise-bench device " + device.adapter().name() + " (" + device.adapter().backend() + ")");
        // The write ceiling: the device's own buffer fill of a 4096^2 FP32 grid (64 MiB), for the simplest fields
        try (var out = buffer(4096L * 4096)) {
            double fill = kernelNanos(e -> e.fill(out, 0));
            System.out.printf("noise-bench %s buffer fill 4096^2 floats: %.1f us (%.3f ns/float, %.1f GB/s)%n",
                    device.adapter().backend(), fill / 1e3, fill / (4096.0 * 4096), 4.0 * 4096 * 4096 / fill);
            NoiseBenchmarkConfigs.csv("gpu-" + device.adapter().backend() + ".csv", HEADER,
                    String.join(",", device.adapter().backend().toString(), "buffer fill", "2D", "4096", "" + 4096 * 4096, "%.1f".formatted(fill), "", ""));
        }
        for (Config c : NoiseBenchmarkConfigs.configs()) {
            try (GpuNoise gpu = c.warp() == null ? GpuNoise.create(device, c.noise()) : GpuNoise.createWarped(device, c.warp(), c.noise())) {
                gpu.prepare();
                for (int n : NoiseBenchmarkConfigs.SIZES_2D) {
                    var g = NoiseBenchmarkConfigs.grid2D(n);
                    float[] dest = new float[(int) g.count()];
                    try (var out = buffer(g.count())) {
                        Consumer<GpuCommandEncoder> fill = e -> gpu.encode2D(e, g, out, 0);
                        double kernel = kernelNanos(fill), resident = residentNanos(fill);
                        double readback = NoiseBenchmarkConfigs.median(() -> { long t0 = System.nanoTime(); gpu.fill2D(g, dest, 0); return System.nanoTime() - t0; }, 7, 300_000_000L);
                        report(c.name(), "2D", n, g.count(), kernel, resident, readback);
                    }
                }
                for (int n : NoiseBenchmarkConfigs.SIZES_3D) {
                    var g = NoiseBenchmarkConfigs.grid3D(n);
                    float[] dest = new float[(int) g.count()];
                    try (var out = buffer(g.count())) {
                        Consumer<GpuCommandEncoder> fill = e -> gpu.encode3D(e, g, out, 0);
                        double kernel = kernelNanos(fill), resident = residentNanos(fill);
                        double readback = NoiseBenchmarkConfigs.median(() -> { long t0 = System.nanoTime(); gpu.fill3D(g, dest, 0); return System.nanoTime() - t0; }, 7, 300_000_000L);
                        report(c.name(), "3D", n, g.count(), kernel, resident, readback);
                    }
                }
            }
        }
    }

    /** The alternative that lost: one generic kernel reading the noise and fractal type from the parameter block. */
    @Test void specializationAblation() {
        for (Config c : NoiseBenchmarkConfigs.configs()) {
            if (!c.name().equals("OpenSimplex2 FBm 4") && !c.name().equals("Cellular") && !c.name().equals("Value")) continue;
            var g2 = NoiseBenchmarkConfigs.grid2D(2048);
            var g3 = NoiseBenchmarkConfigs.grid3D(128);
            double[] k = new double[4];
            boolean was = GpuNoise.specialize;
            try (var out = buffer(g2.count())) {
                for (int generic = 0; generic < 2; generic++) {
                    GpuNoise.specialize = generic == 0;
                    try (GpuNoise gpu = GpuNoise.create(device, c.noise())) {
                        k[2 * generic] = kernelNanos(e -> gpu.encode2D(e, g2, out, 0));
                        k[2 * generic + 1] = kernelNanos(e -> gpu.encode3D(e, g3, out, 0));
                    }
                }
            } finally {
                GpuNoise.specialize = was;
            }
            String backend = device.adapter().backend().toString();
            System.out.printf("noise-bench %s ablation %-20s 2048^2: specialized %.1f us, generic %.1f us; 128^3: specialized %.1f us, generic %.1f us%n",
                    backend, c.name(), k[0] / 1e3, k[2] / 1e3, k[1] / 1e3, k[3] / 1e3);
            NoiseBenchmarkConfigs.csv("ablation-" + backend + ".csv", "backend,config,spec2d_ns,generic2d_ns,spec3d_ns,generic3d_ns",
                    String.join(",", backend, c.name(), "%.1f".formatted(k[0]), "%.1f".formatted(k[2]), "%.1f".formatted(k[1]), "%.1f".formatted(k[3])));
        }
    }
}
