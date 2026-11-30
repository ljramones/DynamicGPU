package org.dynamisengine.nn.inference.llama31metal;

import java.io.BufferedOutputStream;
import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.primitives.PagedKvCache;

/** Observation-only work, outside timing. No projection or attention dispatch is replaced. */
public final class Trace22 {
    private static final int WIDTH = 4096;
    private static final int VOCAB = 128256;
    private static final int DEPTH = 32768;
    private static boolean armed;
    private static GpuReadback[][] reads;

    static void observe(GpuCommandEncoder encoder, int layer, GpuBuffer query, GpuBuffer attention) {
        if (!armed) return;
        if (reads[layer][0] != null) throw new IllegalStateException("Duplicate observation");
        try (var q = query.slice(0, 2L * WIDTH); var a = attention.slice(0, 2L * WIDTH)) {
            reads[layer][0] = encoder.download(q);
            reads[layer][1] = encoder.download(a);
        }
    }

    private static Object field(Object target, String name) throws Exception {
        Field f = target.getClass().getDeclaredField(name);
        f.setAccessible(true);
        return f.get(target);
    }

    private static byte[] floats(float[] values) {
        if (values.length != VOCAB) throw new IllegalStateException("Expected full vocabulary");
        ByteBuffer bytes = ByteBuffer.allocate(VOCAB * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : values) {
            if (!Float.isFinite(value)) throw new IllegalStateException("Nonfinite logits");
            bytes.putFloat(value);
        }
        return bytes.array();
    }

    private static void snapshot(Path out, String name, GpuBuffer source, GpuDevice device,
                                 int[] pageMap, int validTokens) throws Exception {
        int rowBytes = 2 * 128;
        int pageBytes = 8 * 64 * rowBytes;
        try (var enc = device.encoder()) {
            var read = enc.download(source);
            try (var submission = device.queue().submit(enc)) {
                if (!submission.await(Duration.ofMinutes(3))) throw new IllegalStateException("KV read timed out");
                byte[] bytes = read.bytes();
                try (var dst = new BufferedOutputStream(Files.newOutputStream(out.resolve(name)))) {
                    // Reorder physical pages into logical order. Do not persist slack or uninitialized words.
                    for (int p = 0; p < pageMap.length; ++p) {
                        int offset = Math.multiplyExact(pageMap[p], pageBytes);
                        int tokens = Math.min(64, validTokens - p * 64);
                        if (tokens == 64) dst.write(bytes, offset, pageBytes);
                        else for (int head = 0; head < 8; ++head) {
                            dst.write(bytes, offset + head * 64 * rowBytes, tokens * rowBytes);
                            dst.write(new byte[(64 - tokens) * rowBytes]);
                        }
                    }
                }
            }
        }
    }

    public static void main(String[] args) throws Exception {
        Path checkpoint = Path.of(args[0]), tokens = Path.of(args[1]), out = Path.of(args[2]);
        int last = Integer.parseInt(args[3]);
        List<String> lines = Files.readAllLines(tokens);
        if (!lines.getFirst().equals("position,input_token") || lines.size() < DEPTH + last + 1)
            throw new IllegalStateException("Token ledger");
        int[] ids = new int[DEPTH + last];
        for (int i = 0; i < ids.length; ++i) {
            String[] cols = lines.get(i + 1).split(",");
            if (Integer.parseInt(cols[0]) != i) throw new IllegalStateException("Token order");
            ids[i] = Integer.parseInt(cols[1]);
        }
        try (var model = LlamaModel.open(checkpoint, 33280, LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512);
             var session = model.session()) {
            if (model.reconstructionWeightCount() != 224) throw new IllegalStateException("Package route");
            var device = (GpuDevice) field(model, "device");
            var cache = (PagedKvCache) field(field(model, "graph"), "cache");
            var sequence = (PagedKvCache.Sequence) field(session, "sequence");
            Files.write(out.resolve("prefix.f32"), floats(session.prefill(Arrays.copyOf(ids, DEPTH))));
            // Clean public controls on the same prefix in this observer binary with observation disabled.
            for (int i = 1; i <= last; ++i) {
                byte[] logits = floats(session.decode(ids[DEPTH + i - 1]));
                if (i == 1 || i == last) Files.write(out.resolve("control-" + i + ".f32"), logits);
            }
            session.truncate(DEPTH);
            for (int i = 1; i <= last; ++i) {
                armed = i == 1 || i == last;
                if (armed) reads = new GpuReadback[32][2];
                byte[] logits = floats(session.decode(ids[DEPTH + i - 1]));
                if (armed) {
                    if (!Arrays.equals(logits, Files.readAllBytes(out.resolve("control-" + i + ".f32"))))
                        throw new IllegalStateException("Capture changed full public logits");
                    Files.write(out.resolve("logits-" + i + ".f32"), logits);
                    for (int layer = 0; layer < 32; ++layer) {
                        Files.write(out.resolve("q-" + i + "-" + layer + ".f16"), reads[layer][0].bytes());
                        Files.write(out.resolve("attention-" + i + "-" + layer + ".f16"), reads[layer][1].bytes());
                    }
                    reads = null; armed = false;
                }
            }
            int[] map = sequence.pages();
            if (Arrays.stream(map).distinct().count() != map.length || map.length != Math.ceilDiv(ids.length, 64))
                throw new IllegalStateException("Logical/physical page count");
            Files.writeString(out.resolve("pages.txt"), Arrays.toString(map));
            for (int layer = 0; layer < 32; ++layer) {
                snapshot(out, "keys-" + layer + ".f16", cache.keys(layer), device, map, ids.length);
                snapshot(out, "values-" + layer + ".f16", cache.values(layer), device, map, ids.length);
            }
        }
        System.out.println("Captured all layers, heads, two advancing calls and identical full public logits");
    }
}
