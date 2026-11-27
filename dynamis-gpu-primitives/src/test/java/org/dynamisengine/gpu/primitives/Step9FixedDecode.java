package org.dynamisengine.gpu.primitives;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.function.Consumer;
import java.util.function.IntConsumer;
import java.util.function.Supplier;
import org.dynamisengine.gpu.api.compute.*;

import static org.junit.jupiter.api.Assertions.*;

/** Fixed, synchronous 4K decode. Each round times every resource policy both with and without inner clocks. */
final class Step9FixedDecode {
    private static final String[] ARMS = {"checked-fresh", "checked-reuse", "mapped-fresh", "mapped-replay"};
    // Eight-condition Williams design. Rotating this row balances order and first-order carryover.
    private static final int[] BASE = {0, 1, 7, 2, 6, 3, 5, 4};
    private static final int GROUPS = 4;
    private static final int TOKENS = GROUPS * BASE.length;
    private static final Duration WAIT = Duration.ofSeconds(120);
    private static final String BACKEND = "METAL";
    private static final int REPORTS = 64;

    private record Fixture(GpuDevice device, Consumer<GpuCommandEncoder> ordinary, Consumer<GpuCommandEncoder> reuse,
                           Consumer<GpuCommandEncoder> mapped, ReplayErrorReports reports, GpuRecording recording) { }

    private record Sample(long start, long created, long recorded, long submitted, long waited,
                          long checked, long closed, long gpu) { }

    private record Observation(Sample sample, long[] fields) { }

    /** The diagnostic build adds this class. A stock library can compile all test sources without the overlay. */
    private static final class InternalClocks {
        final MethodHandle begin, end;
        final String[] names;

        InternalClocks() {
            try {
                Class<?> trace = Class.forName("org.dynamisengine.gpu.api.compute.spi.Step9Trace");
                var lookup = MethodHandles.publicLookup();
                begin = lookup.findStatic(trace, "begin", MethodType.methodType(void.class, boolean.class));
                end = lookup.findStatic(trace, "end", MethodType.methodType(long[].class));
                names = (String[]) lookup.findStatic(trace, "fields", MethodType.methodType(String[].class)).invokeExact();
            } catch (Throwable t) { throw new AssertionError("The Step 9 diagnostic overlay is required", t); }
        }

        void start(boolean enabled) {
            try { begin.invokeExact(enabled); }
            catch (Throwable t) { throw new AssertionError(t); }
        }

        long[] finish() {
            try { return (long[]) end.invokeExact(); }
            catch (Throwable t) { throw new AssertionError(t); }
        }
    }

    static void run(GpuDevice device, Consumer<GpuCommandEncoder> ordinary, Consumer<GpuCommandEncoder> reuse,
                    Consumer<GpuCommandEncoder> differentInput, Consumer<GpuCommandEncoder> prefill,
                    Supplier<short[]> output, IntConsumer setPosition, int minutes) {
        assertEquals(BACKEND, device.adapter().backend().name());
        InternalClocks clocks = new InternalClocks();
        BenchRaw.header("s9-fixed-setup", "backend|record_ns|dispatches|context|layers|upload_bytes|reports");
        BenchRaw.header("s9-fixed-check", "backend|phase|arm|values|hash");
        BenchRaw.header("s9-fixed-fault", "backend|arm|delivery|cleared");
        BenchRaw.header("s9-fixed-prefill", "backend|cycle|start_ns|closed_ns|gpu_ns");
        BenchRaw.header("s9-fixed", "backend|cycle|group|order|arm|inner|start_ns|created_ns|recorded_ns|submitted_ns|waited_ns|checked_ns|closed_ns|gpu_ns|"
                + String.join("|", clocks.names));
        BenchRaw.header("s9-fixed-total", "backend|cycles|tokens|elapsed_ns");
        StringBuilder raw = new StringBuilder();
        try (var reports = new ReplayErrorReports(device, REPORTS)) {
            var mapped = reports.redirect(ordinary);
            long setup = System.nanoTime();
            GpuRecording recording;
            try (var encoder = device.encoder()) {
                mapped.accept(encoder);
                recording = encoder.record();
            }
            long recordTime = System.nanoTime() - setup;
            try (recording) {
                Fixture f = new Fixture(device, ordinary, reuse, mapped, reports, recording);
                assertEquals(448, recording.dispatches());
                BenchRaw.line(raw, "s9-fixed-setup", BACKEND, recordTime, recording.dispatches(), 4096, 32, 8192, REPORTS);
                sample(device, ordinary, null, null, false, false);
                short[] expected = output.get();
                assertEquals(4096, expected.length);
                for (short x : expected) assertTrue(Float.isFinite(Float.float16ToFloat(x)));
                sample(device, differentInput, null, null, false, false);
                assertFalse(Arrays.equals(expected, output.get()));
                faults(f, setPosition, raw);
                verifyOutputs(f, differentInput, output, expected, "before", raw);
                BenchRaw.flush(raw);

                Observation[] obs = new Observation[TOKENS];
                long start = System.nanoTime();
                int cycle = 0;
                long elapsed;
                do {
                    var p = sample(device, prefill, null, null, false, false);
                    for (int i = 0; i < TOKENS; i++) {
                        int condition = condition(cycle, i);
                        boolean inner = (condition & 1) == 1;
                        clocks.start(inner);
                        Sample s;
                        long[] fields;
                        try { s = token(f, condition / 2, inner, false); }
                        finally { fields = clocks.finish(); }
                        assertEquals(clocks.names.length, fields.length);
                        obs[i] = new Observation(s, fields);
                    }
                    BenchRaw.line(raw, "s9-fixed-prefill", BACKEND, cycle, p.start, p.closed, p.gpu);
                    for (int i = 0; i < TOKENS; i++) append(raw, cycle, i, obs[i]);
                    BenchRaw.flush(raw);
                    cycle++;
                    elapsed = System.nanoTime() - start;
                } while (elapsed < minutes * 60_000_000_000L || (cycle & 1) != 0);
                verifyOutputs(f, differentInput, output, expected, "after", raw);
                BenchRaw.line(raw, "s9-fixed-total", BACKEND, cycle, (long) cycle * TOKENS, elapsed);
                BenchRaw.flush(raw);
            }
        }
    }

    private static int condition(int cycle, int i) {
        int group = cycle * GROUPS + i / BASE.length;
        return (group + BASE[i % BASE.length]) % BASE.length;
    }

    private static void append(StringBuilder raw, int cycle, int index, Observation observation) {
        int c = condition(cycle, index);
        Sample s = observation.sample;
        // Missing clocks are blank. Each raw row is produced after its entire 32-token cycle.
        Object[] row = new Object[14 + observation.fields.length];
        int n = 0;
        row[n++] = BACKEND;
        row[n++] = cycle;
        row[n++] = index / BASE.length;
        row[n++] = index % BASE.length;
        row[n++] = ARMS[c / 2];
        row[n++] = c & 1;
        row[n++] = s.start;
        row[n++] = s.created == 0 ? "" : s.created;
        row[n++] = s.recorded == 0 ? "" : s.recorded;
        row[n++] = s.submitted == 0 ? "" : s.submitted;
        row[n++] = s.waited == 0 ? "" : s.waited;
        row[n++] = s.checked == 0 ? "" : s.checked;
        row[n++] = s.closed;
        row[n++] = s.gpu;
        for (long v : observation.fields) row[n++] = v;
        BenchRaw.line(raw, "s9-fixed", row);
    }

    private static Sample token(Fixture f, int arm, boolean inner, boolean fault) {
        return switch (arm) {
            case 0 -> sample(f.device, f.ordinary, null, null, inner, false);
            case 1 -> sample(f.device, f.reuse, null, null, inner, false);
            case 2 -> sample(f.device, f.mapped, null, f.reports, inner, fault);
            case 3 -> sample(f.device, null, f.recording, f.reports, inner, fault);
            default -> throw new AssertionError(arm);
        };
    }

    private static Sample sample(GpuDevice device, Consumer<GpuCommandEncoder> body, GpuRecording recording,
                                 ReplayErrorReports reports, boolean inner, boolean mappedFault) {
        var queue = device.queue();
        long start = System.nanoTime();
        long created = 0, recorded = 0, submitted, waited, checked, gpu;
        try (var encoder = recording == null ? device.encoder() : null) {
            if (encoder != null) {
                if (inner) created = System.nanoTime();
                body.accept(encoder);
                if (inner) recorded = System.nanoTime();
            } else if (inner) recorded = start;
            try (var sub = recording == null ? queue.submit(encoder) : queue.submit(recording)) {
                submitted = inner ? System.nanoTime() : 0;
                boolean ok = sub.await(WAIT);
                waited = inner ? System.nanoTime() : 0;
                if (!ok) throw new AssertionError("Timed out awaiting the token");
                if (reports != null) reports.verify(mappedFault);
                checked = inner && reports != null ? System.nanoTime() : waited;
                gpu = sub.gpuTime().orElseThrow().toNanos();
            }
        }
        long closed = System.nanoTime();
        assertTrue(gpu > 0);
        return new Sample(start, created, recorded, submitted, waited, checked, closed, gpu);
    }

    private static void faults(Fixture f, IntConsumer position, StringBuilder raw) {
        for (int arm = 0; arm < ARMS.length; arm++) {
            token(f, arm, false, false);
            position.accept(-1);
            try {
                if (arm < 2) {
                    int selected = arm;
                    var failure = assertThrows(ComputeException.class, () -> token(f, selected, false, false));
                    assertEquals(ComputeException.Code.KERNEL_ERROR, failure.code());
                    assertTrue(failure.getMessage().contains("codes 0x00000001, first index 0, 1 report(s)"));
                } else token(f, arm, false, true);
            } finally { position.accept(4095); }
            token(f, arm, false, false);
            BenchRaw.line(raw, "s9-fixed-fault", BACKEND, ARMS[arm], arm < 2 ? "submission" : "mapped-64", true);
        }
    }

    private static void verifyOutputs(Fixture f, Consumer<GpuCommandEncoder> other, Supplier<short[]> read,
                                      short[] expected, String phase, StringBuilder raw) {
        for (int arm = 0; arm < ARMS.length; arm++) {
            sample(f.device, other, null, null, false, false);
            token(f, arm, false, false);
            short[] actual = read.get();
            assertArrayEquals(expected, actual);
            try {
                byte[] digest = MessageDigest.getInstance("SHA-256").digest(TransformerBlockConformance.bytes(actual));
                BenchRaw.line(raw, "s9-fixed-check", BACKEND, phase, ARMS[arm], actual.length, HexFormat.of().formatHex(digest));
            } catch (NoSuchAlgorithmException e) { throw new AssertionError(e); }
        }
    }
}
