package org.dynamisengine.gpu.texture;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import org.dynamisengine.texture.mip.MipPlan;

/** Packs each axis as an offset array followed by ordered (index, weight) pairs. */
final class MipTables {
    final int[] horizontal, vertical;
    final ByteBuffer taps;

    MipTables(MipPlan plan) {
        int n = plan.levels().size();
        horizontal = new int[n];
        vertical = new int[n];
        long words = 0;
        for (int i = 1; i < n; i++) {
            var level = plan.levels().get(i);
            words += words(level.horizontal()) + words(level.vertical());
        }
        taps = ByteBuffer.allocate(Math.toIntExact(Math.max(1, words) * 4)).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 1; i < n; i++) {
            var level = plan.levels().get(i);
            horizontal[i] = pack(level.horizontal());
            vertical[i] = pack(level.vertical());
        }
    }

    private static long words(List<MipPlan.Taps> rows) {
        long count = rows.size() + 1L;
        for (var row : rows) count += row.indices().byteSize() / 2;
        return count;
    }

    private int pack(List<MipPlan.Taps> rows) {
        int start = taps.position() / 4;
        taps.position((start + rows.size() + 1) * 4);
        int pointer = start;
        for (var row : rows) {
            taps.putInt(pointer++ * 4, taps.position() / 4);
            var indices = row.indices();
            var weights = row.weights();
            for (long at = 0; at < indices.byteSize(); at += 4) {
                taps.putInt(indices.get(ValueLayout.JAVA_INT, at));
                taps.putInt(weights.get(ValueLayout.JAVA_INT, at));
            }
        }
        taps.putInt(pointer * 4, taps.position() / 4);
        return start;
    }

    static MemorySegment littleEndian(MemorySegment nativeWords) {
        var bytes = ByteBuffer.allocate(Math.toIntExact(nativeWords.byteSize())).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asIntBuffer().put(nativeWords.toArray(ValueLayout.JAVA_INT));
        return MemorySegment.ofBuffer(bytes);
    }
}
