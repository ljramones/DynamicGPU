package org.dynamisengine.gpu.primitives;

import static org.junit.jupiter.api.Assertions.*;
import static org.dynamisengine.gpu.primitives.TransformerBlockConformance.*;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.dynamisengine.gpu.api.compute.*;

/** Capture only the dispatch metadata that changes with KV position on this measured topology. */
final class Step9MovingCommands implements GpuCommandEncoder {
    static final int FAULT_ROPE = 17; // the K rotation in zero-based layer 8
    private static final Map<String,Integer> KV = GemmF16.KERNELS.parameterOffsets("kv_write");
    private static final Map<String,Integer> ATT = GemmF16.KERNELS.parameterOffsets("attn_flash_128");
    private final GpuCommandEncoder delegate;
    private final boolean capture;
    private final GpuBuffer invalidPosition;
    private final List<Integer> writes = new ArrayList<>(), reads = new ArrayList<>(), combines = new ArrayList<>();
    private int dispatches, ropeCount, faultDispatch = -1;
    private byte[] kv, attention;
    private Dimensions readGroups;
    int copies;

    Step9MovingCommands(GpuCommandEncoder delegate, boolean capture, GpuBuffer invalidPosition) {
        this.delegate = delegate;
        this.capture = capture;
        this.invalidPosition = invalidPosition;
    }

    @Override public GpuCommandEncoder dispatch(GpuComputePipeline p, Map<Integer, ? extends GpuBuffer> bindings,
            byte[] params, Dimensions groups, String label) {
        if ("rope".equals(label) && ropeCount++ == FAULT_ROPE) {
            faultDispatch = dispatches;
            if (invalidPosition != null) {
                var changed = new HashMap<Integer,GpuBuffer>(bindings);
                changed.put(1, invalidPosition);
                bindings = changed;
            }
        }
        if (capture) {
            switch (label) {
                case "kv.write" -> {
                    writes.add(dispatches);
                    if (kv == null) kv = params.clone();
                    else assertArrayEquals(kv, params);
                }
                case "attention.decode", "attention.combine" -> {
                    if (label.equals("attention.decode")) {
                        reads.add(dispatches);
                        readGroups = groups;
                    } else combines.add(dispatches);
                    if (attention == null) attention = params.clone();
                    else assertArrayEquals(attention, params);
                }
                default -> { }
            }
        }
        delegate.dispatch(p, bindings, params, groups, label);
        dispatches++;
        return this;
    }

    void checkTopology(int layers) {
        assertEquals(layers*2, ropeCount);
        assertTrue(faultDispatch >= 0);
        if (capture) {
            assertEquals(layers, writes.size());
            assertEquals(layers, reads.size());
            assertEquals(layers, combines.size());
            assertEquals(layers*14, dispatches);
            assertEquals(readGroups.z(), word(attention, ATT.get("splits")));
        }
    }

    void faultPosition(GpuRecording recording, GpuBuffer buffer) {
        recording.bind(faultDispatch, 1, buffer);
    }

    /** All 96 scalar blocks change on each token. The captured scratch capacity and group counts must still match. */
    void update(GpuRecording recording, int pos, GpuBuffer newTable) {
        var shape = new AttentionF16.Shape(H, 1, pos+1, HD, (float)(1 / Math.sqrt(HD)), true, KVH, pos+1);
        int[] split = AttentionF16.split(shape, true);
        if (split[0] != word(attention, ATT.get("splits")) || split[1] != word(attention, ATT.get("splitKeys")))
            throw new IllegalStateException("Moving decode crossed a split/scratch topology boundary at " + pos);
        ByteBuffer.wrap(kv).order(ByteOrder.LITTLE_ENDIAN).putInt(KV.get("position"), pos);
        ByteBuffer.wrap(attention).order(ByteOrder.LITTLE_ENDIAN).putInt(ATT.get("keys"), pos+1)
                .putInt(ATT.get("cacheKeys"), pos+1);
        for (int id : writes) {
            recording.parameters(id, kv);
            if (newTable != null) recording.bind(id, 4, newTable);
        }
        for (int id : reads) {
            recording.parameters(id, attention);
            // No per-head length mask. Both the live page table and its read-only placeholder use this table.
            if (newTable != null) recording.bind(id, 5, newTable).bind(id, 6, newTable);
        }
        for (int id : combines) recording.parameters(id, attention);
    }

    private static int word(byte[] bytes, int offset) {
        return ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).getInt(offset);
    }
    @Override public GpuCommandEncoder dispatch(GpuComputePipeline p, Map<Integer,? extends GpuBuffer> bindings,
            byte[] params, Dimensions groups) { return dispatch(p, bindings, params, groups, ""); }
    @Override public GpuCommandEncoder upload(GpuBuffer dst, byte[] bytes) { delegate.upload(dst,bytes); return this; }
    @Override public GpuReadback download(GpuBuffer src) { return delegate.download(src); }
    @Override public GpuCommandEncoder copy(GpuBuffer src, GpuBuffer dst) { copies++; delegate.copy(src,dst); return this; }
    @Override public GpuCommandEncoder fill(GpuBuffer dst, int pattern) { delegate.fill(dst,pattern); return this; }
    @Override public GpuCommandEncoder resetErrors(GpuBuffer errors) { delegate.resetErrors(errors); return this; }
    @Override public GpuCommandEncoder checkErrors(GpuBuffer errors) { delegate.checkErrors(errors); return this; }
    @Override public void close() { throw new UnsupportedOperationException("owned by caller"); }
}
