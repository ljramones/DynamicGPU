package org.dynamisengine.gpu.noise;

import static org.junit.jupiter.api.Assertions.assertTrue;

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
                if (!c.has3D()) continue;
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
