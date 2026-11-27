package org.dynamisengine.gpu.primitives;

import static org.junit.jupiter.api.Assertions.*;
import static org.dynamisengine.gpu.primitives.TransformerBlockConformance.*;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HexFormat;
import java.util.SplittableRandom;
import org.dynamisengine.gpu.api.compute.*;

/** A single reusable command list follows eight teacher-forced synthetic inputs across a physical KV page boundary. */
final class Step9MovingProbe {
    private static final int START = 4030, STEPS = 8, LAYERS = 32;
    private enum Arm { CHECKED_FRESH, MAPPED_FRESH, MAPPED_REPLAY }
    private record Token(long wall, long gpu, long updates, long recording, long closing, int patched, int rebound) { }
    private record Outcome(byte[][] hidden, byte[][] kv) { }

    private final TransformerBlockConformance f;
    private final TransformerBlockConformance.Model model;
    private final StringBuilder raw = new StringBuilder();
    private final GpuBuffer invalid;

    private Step9MovingProbe(TransformerBlockConformance f, TransformerBlockConformance.Model model, GpuBuffer invalid) {
        this.f = f; this.model = model; this.invalid = invalid;
    }

    static void run(TransformerBlockConformance f, TransformerBlockConformance.Model model) {
        assertEquals("METAL", f.device.adapter().backend().name());
        assertEquals(LAYERS, f.layers);
        assertEquals(12, f.rounds);
        assertEquals(QuantizedMatrix.Format.Q4K, model.wq.q.format());
        try (var scratch = f.new Activations(1); var invalid = f.buffer(16);
             var seed = f.sequence(model, scratch, 0, START, new SplittableRandom(f.seed ^ 71009))) {
            byte[] bad = new byte[16];
            ByteBuffer.wrap(bad).order(ByteOrder.nativeOrder()).putInt(-1);
            f.run(e -> e.upload(invalid, bad));
            var probe = new Step9MovingProbe(f, model, invalid);
            probe.execute(seed);
        }
    }

    private void execute(PagedKvCache.Sequence seed) {
        BenchRaw.header("s9-move", "round|order|arm|step|position|keys|pages|page_id|input_sha256|hidden_sha256|kv_sha256"
                + "|wall_ns|gpu_ns|updates_ns|record_ns|close_ns|patched|rebound");
        BenchRaw.header("s9-move-setup", "round|arm|fork_and_buffers_ns|recording_close_ns");
        BenchRaw.header("s9-move-fault", "arm|slot|layer|operand|code|index|count|delivery|clear");
        BenchRaw.header("s9-move-done", "rounds|steps|arms|layers|kv_bytes_per_step|hidden_bytes");
        int[][] orders = GpuBenchmark.orders(3);
        // Untimed correctness pass also triggers pipeline compilation and exercises fault recovery on each arm.
        for (int round = -1; round < f.rounds; round++) {
            byte[][] input = new byte[STEPS][];
            for (int s = 0; s < STEPS; s++)
                input[s] = bytes(gaussianHalves(D, 1, new SplittableRandom(83191L + 1009L*round + s + f.seed)));
            Outcome expected = null;
            for (int order = 0; order < Arm.values().length; order++) {
                Arm arm = Arm.values()[orders[Math.floorMod(round, orders.length)][order]];
                Outcome got = trajectory(seed, input, arm, round, order);
                if (expected == null) expected = got;
                else {
                    for (int s = 0; s < STEPS; s++) {
                        assertArrayEquals(expected.hidden[s], got.hidden[s], "hidden at " + arm + " position " + (START+s));
                        assertArrayEquals(expected.kv[s], got.kv[s], "all layer K/V at " + arm + " position " + (START+s));
                    }
                }
            }
            BenchRaw.flush(raw);
        }
        BenchRaw.line(raw,"s9-move-done",f.rounds,STEPS,Arm.values().length,LAYERS,LAYERS*2*KD*2,2*D);
        BenchRaw.flush(raw);
    }

    private Outcome trajectory(PagedKvCache.Sequence seed, byte[][] inputs, Arm arm, int round, int order) {
        long setupStart = System.nanoTime();
        try (var seq = model.cache.fork(seed); var a = f.new Activations(1);
             var t = new Trajectory(seq, a, arm)) {
            // No timed step shares its writable tail with another arm. Make the partial page private exactly once.
            f.run(e -> model.cache.reserve(e, seq, 1));
            model.cache.truncate(seq, START);
            long setup = System.nanoTime() - setupStart;
            byte[][] hidden = new byte[STEPS][];
            Token[] times = new Token[STEPS];
            int[] pageIds = new int[STEPS];
            for (int step = 0; step < STEPS; step++) {
                int pos = START + step;
                if (round == -1 && step == 3) {
                    t.token(pos, inputs[step], true, true);
                    // Retry the failed slot with a valid position before advancing the dependent sequence.
                    times[step] = t.token(pos, inputs[step], false, false);
                    BenchRaw.line(raw,"s9-move-fault",arm,Step9MovingCommands.FAULT_ROPE,8,"K",1,0,1,
                            arm == Arm.CHECKED_FRESH ? "submission" : "mapped-after-await",1);
                } else times[step] = t.token(pos, inputs[step], false, true);
                assertEquals(pos+1, seq.tokens());
                pageIds[step] = seq.pages()[pos/PAGE];
                var h = f.halves(a.x0, D);
                for (short x : h) assertTrue(Float.isFinite(Float.float16ToFloat(x)));
                hidden[step] = bytes(h);
                if (step > 0) assertFalse(Arrays.equals(hidden[step-1], hidden[step]), "repeated hidden state");
            }
            assertNotEquals(pageIds[1], pageIds[2], "expected a new physical KV page at 4032");
            byte[][] kv = readKv(seq);
            int records = arm == Arm.MAPPED_REPLAY ? 1 : 0;
            assertEquals(records, t.records);
            long closeNs = t.releaseRecording();
            if (round >= 0) {
                BenchRaw.line(raw,"s9-move-setup",round,arm,setup,closeNs);
                for (int s=0;s<STEPS;s++) {
                    Token z = times[s];
                    BenchRaw.line(raw,"s9-move",round,order,arm,s,START+s,START+s+1,(START+s)/PAGE+1,pageIds[s],
                            hash(inputs[s]),hash(hidden[s]),hash(kv[s]),z.wall,z.gpu,z.updates,z.recording,z.closing,z.patched,z.rebound);
                }
            }
            return new Outcome(hidden, kv);
        }
    }

    private final class Trajectory implements AutoCloseable {
        final PagedKvCache.Sequence seq;
        final TransformerBlockConformance.Activations a;
        final Arm arm;
        final ReplayErrorReports errors;
        final GpuBuffer input, position;
        GpuRecording rec;
        Step9MovingCommands template;
        int records;

        Trajectory(PagedKvCache.Sequence seq, TransformerBlockConformance.Activations a, Arm arm) {
            this.seq = seq; this.a = a; this.arm = arm;
            errors = arm == Arm.CHECKED_FRESH ? null : new ReplayErrorReports(f.device, 2*LAYERS);
            input = errors == null ? null : staging(2*D);
            position = errors == null ? null : staging((int)a.positions.bytes());
        }

        Token token(int pos, byte[] bytes, boolean fault, boolean grow) {
            long began = System.nanoTime();
            byte[] posBytes = new byte[(int)a.positions.bytes()];
            ByteBuffer.wrap(posBytes).order(ByteOrder.nativeOrder()).putInt(pos);
            boolean replay = arm == Arm.MAPPED_REPLAY;
            boolean first = replay && rec == null;
            int oldPages = Math.ceilDiv(seq.tokens(),PAGE);
            long recordNs = 0, updateNs = 0, gpu, workDone;
            int patched = 0, rebound = 0;
            try (var e = f.device.encoder()) {
                if (grow) {
                    // This fixture's writable pages are private. Fail if reserve ever starts emitting copy-on-write commands.
                    var reserve = new Step9MovingCommands(e,false,null);
                    model.cache.reserve(reserve,seq,1);
                    assertEquals(0,reserve.copies);
                }
                boolean newPage = Math.ceilDiv(seq.tokens(),PAGE) != oldPages;
                if (errors == null) {
                    e.upload(a.x0,bytes).upload(a.positions,posBytes);
                } else {
                    try (var m = input.map(Access.WRITE)) { m.bytes().put(bytes); }
                    try (var m = position.map(Access.WRITE)) { m.bytes().put(posBytes); }
                    if (!replay || first) e.copy(input,a.x0).copy(position,a.positions);
                }

                if (!replay || first) {
                    long recordStart = System.nanoTime();
                    // Ordinary checked and mapped fresh use their ordinary model path on every clean token.
                    if (first || fault) {
                        var wrap = new Step9MovingCommands(e,first,fault ? invalid : null);
                        if (first) template = wrap;
                        forward(wrap,pos);
                        wrap.checkTopology(LAYERS);
                    } else forward(e,pos);
                    if (first) { rec = e.record(); records++; recordNs = System.nanoTime()-recordStart; }
                    updateNs = recordStart-began;
                } else {
                    if (newPage) {
                        try (var table = model.cache.table(seq)) { template.update(rec,pos,table); }
                        rebound = 3*LAYERS;
                    } else template.update(rec,pos,null);
                    if (fault || !grow) template.faultPosition(rec, fault ? invalid : a.positions);
                    patched = 3*LAYERS;
                    updateNs = System.nanoTime()-began;
                }
                try (var sub = replay ? f.device.queue().submit(rec) : f.device.queue().submit(e)) {
                    if (arm == Arm.CHECKED_FRESH && fault) {
                        var exc = assertThrows(ComputeException.class, () -> sub.await(WAIT));
                        assertEquals(ComputeException.Code.KERNEL_ERROR,exc.code());
                        assertTrue(exc.getMessage().contains("codes 0x00000001, first index 0, 1 report(s)"), exc.getMessage());
                        gpu = 0;
                    } else {
                        assertTrue(sub.await(WAIT));
                        if (errors != null) errors.verifySelected(fault ? Step9MovingCommands.FAULT_ROPE : -1);
                        gpu = sub.gpuTime().orElseThrow().toNanos();
                    }
                    workDone = System.nanoTime();
                }
            }
            long end = System.nanoTime();
            return new Token(end-began,gpu,updateNs,recordNs,end-workDone,patched,rebound);
        }

        private void forward(GpuCommandEncoder encoder, int pos) {
            if (errors == null) model.forward(encoder,a,1,pos,seq,LAYERS);
            else errors.redirect(e -> model.forward(e,a,1,pos,seq,LAYERS)).accept(encoder);
        }
        long releaseRecording() {
            if (rec == null) return 0;
            long start = System.nanoTime();
            rec.close(); rec = null;
            return System.nanoTime()-start;
        }
        @Override public void close() {
            releaseRecording();
            if (errors != null) { errors.close(); position.close(); input.close(); }
        }
    }

    private GpuBuffer staging(int size) {
        return f.device.allocate(new BufferDescriptor(size,EnumSet.of(BufferUsage.TRANSFER_SOURCE, BufferUsage.MAP_WRITE),Placement.SHARED));
    }

    /** Download the two touched pages of every layer. Extract every head's K and V bytes for each written position. */
    private byte[][] readKv(PagedKvCache.Sequence seq) {
        int[] pages = seq.pages();
        int first = START/PAGE, last = (START+STEPS-1)/PAGE;
        int pageCount = last-first+1;
        long pageBytes = model.cache.config().pageBytes();
        int headBytes = 2*HD;
        var reads = new GpuReadback[LAYERS][2][pageCount];
        try (var e = f.device.encoder()) {
            for (int layer=0;layer<LAYERS;layer++) for (int kind=0;kind<2;kind++) {
                var pool = kind==0 ? model.cache.keys(layer) : model.cache.values(layer);
                for (int p=first;p<=last;p++) {
                    try (var page=pool.slice(pages[p]*pageBytes,pageBytes)) { reads[layer][kind][p-first]=e.download(page); }
                }
            }
            try (var sub=f.device.queue().submit(e)) { assertTrue(sub.await(WAIT)); }
        }
        byte[][] result = new byte[STEPS][LAYERS*2*KVH*headBytes];
        for (int layer=0;layer<LAYERS;layer++) for (int kind=0;kind<2;kind++) {
            for (int page=first;page<=last;page++) {
                byte[] source = reads[layer][kind][page-first].bytes();
                for (int s=0;s<STEPS;s++) {
                    int pos=START+s;
                    if (pos/PAGE!=page) continue;
                    for (int h=0;h<KVH;h++)
                        System.arraycopy(source,(h*PAGE+pos%PAGE)*headBytes,result[s],((layer*2+kind)*KVH+h)*headBytes,headBytes);
                }
            }
        }
        return result;
    }

    private static String hash(byte[] data) {
        try { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(data)); }
        catch (NoSuchAlgorithmException ex) { throw new AssertionError(ex); }
    }
}
