package org.dynamisengine.gpu.noise;

import java.nio.ByteOrder;
import java.time.Duration;
import java.util.EnumSet;
import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.BufferDescriptor;
import org.dynamisengine.gpu.api.compute.BufferUsage;
import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.Placement;
import org.dynamisengine.gpu.api.compute.kit.Checks;

/** Reusable host-visible output buffer for a synchronous scalar grid fill. */
final class NoiseReadback implements AutoCloseable {
    interface Body { void encode(GpuCommandEncoder e, GpuBuffer out); }

    private static final Duration WAIT = Duration.ofMinutes(5);
    private final GpuDevice device;
    private GpuBuffer readback;

    NoiseReadback(GpuDevice device) { this.device = device; }

    static int mappedCount(long floats) {
        if (floats > Integer.MAX_VALUE / Float.BYTES) {
            throw new IllegalArgumentException("Java readback exceeds the mapped buffer size; use a smaller grid");
        }
        return (int) floats;
    }

    private static int hostRange(long count, float[] dest, int destOffset) {
        Checks.notNull(dest, "dest");
        if (destOffset < 0 || destOffset > dest.length || dest.length - destOffset < count) {
            throw new IllegalArgumentException("dest holds " + dest.length + " floats; the grid needs " + count + " from " + destOffset);
        }
        return (int) count;
    }

    /** Encodes into a reused shared buffer, submits, waits and copies out through a mapping. */
    void fill(long count, float[] dest, int destOffset, Body body) {
        int n = hostRange(count, dest, destOffset);
        long bytes = 4L * n;
        if (readback == null || readback.bytes() < bytes) {
            if (readback != null) { readback.close(); readback = null; }
            readback = device.allocate(new BufferDescriptor(bytes, EnumSet.of(BufferUsage.STORAGE, BufferUsage.MAP_READ),
                    Placement.SHARED).withLabel("noise"));
        }
        try (var encoder = device.encoder()) {
            body.encode(encoder, readback);
            try (var submission = device.queue().submit(encoder)) {
                if (!submission.await(WAIT)) throw new ComputeException(ComputeException.Code.TIMEOUT, "noise fill timed out after " + WAIT);
            }
        }
        try (var mapping = readback.map(Access.READ)) {
            mapping.bytes().order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(0, dest, destOffset, n);
        }
    }

    @Override public void close() {
        if (readback != null) { readback.close(); readback = null; }
    }
}
