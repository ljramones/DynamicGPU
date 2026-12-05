package org.dynamisengine.gpu.metal;

import java.nio.ByteBuffer;
import java.time.Duration;
import java.util.EnumMap;
import java.util.Objects;
import java.util.Set;
import org.dynamisengine.gpu.api.buffer.GpuBufferHandle;
import org.dynamisengine.gpu.api.buffer.GpuBufferUsage;
import org.dynamisengine.gpu.api.buffer.GpuMemoryLocation;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.error.GpuErrorCode;
import org.dynamisengine.gpu.api.error.GpuException;
import org.dynamisengine.gpu.api.resource.GpuMeshResource;
import org.dynamisengine.gpu.api.upload.GpuGeometryUploadPlan;
import org.dynamisengine.gpu.api.upload.GpuUploadExecutor;

/**
 * Blocking geometry uploads on a caller-owned Metal device. Use the device's owner thread for
 * upload and resource release. Bind each returned MTLBuffer at its offsetBytes() and retain
 * the resource until the renderer completes its last use. Close this executor to release staging and retired destinations. Live mesh resources can outlast the executor.
 */
public final class MetalGpuUploadExecutor implements GpuUploadExecutor, AutoCloseable {
    private static final Set<BufferUsage> STAGING = Set.of(BufferUsage.MAP_WRITE, BufferUsage.TRANSFER_SOURCE);
    private static final Duration BLOCKING_WAIT = Duration.ofNanos(Long.MAX_VALUE);
    private static final Set<BufferUsage> GEOMETRY = Set.of(BufferUsage.TRANSFER_DESTINATION, BufferUsage.TRANSFER_SOURCE);
    private final Thread owner = Thread.currentThread();
    private final GpuDevice device;
    private final long maxRetainedBytesPerStream;
    private final EnumMap<GpuBufferUsage, GpuBuffer> retired = new EnumMap<>(GpuBufferUsage.class);
    private GpuBuffer vertexStaging;
    private GpuBuffer indexStaging;
    private boolean closed;

    public MetalGpuUploadExecutor(GpuDevice device) {
        this(device, MetalDriver.BLOCK_BYTES);
    }

    /**
     * Retains at most one released dedicated vertex buffer and one released dedicated index buffer.
     * The byte limit applies to each retained buffer. Zero disables dedicated destination reuse.
     */
    public MetalGpuUploadExecutor(GpuDevice device, long maxRetainedBytesPerStream) {
        if (maxRetainedBytesPerStream < 0) throw new IllegalArgumentException("Negative retention limit");
        this.maxRetainedBytesPerStream = maxRetainedBytesPerStream;
        this.device = Objects.requireNonNull(device, "device");
        if (device.adapter().backend() != Backend.METAL) {
            throw new IllegalArgumentException("A native Metal device is required");
        }
    }

    @Override public GpuMeshResource upload(GpuGeometryUploadPlan plan) throws GpuException {
        checkOwner();
        Objects.requireNonNull(plan, "plan");
        if (closed) throw new IllegalStateException("Metal upload executor is closed");
        if (!plan.vertexData().hasRemaining()) {
            return new GpuMeshResource(null, null, plan.vertexLayout(), plan.indexType(), plan.submeshes());
        }
        Binding vertices = null;
        Binding indices = null;
        boolean complete = false;
        try (var encoder = device.encoder()) {
            vertices = stage(encoder, plan.vertexData(), GpuBufferUsage.VERTEX);
            if (plan.indexData() != null && plan.indexData().hasRemaining()) {
                indices = stage(encoder, plan.indexData(), GpuBufferUsage.INDEX);
            }
            try (var submission = device.queue().submit(encoder)) {
                if (!submission.await(BLOCKING_WAIT)) {
                    throw new GpuException(GpuErrorCode.BACKEND_INIT_FAILED, "Metal geometry upload timed out", true);
                }
            }
            var mesh = new GpuMeshResource(vertices, indices, plan.vertexLayout(), plan.indexType(), plan.submeshes());
            complete = true;
            return mesh;
        } catch (ComputeException e) {
            throw new GpuException(GpuErrorCode.BACKEND_INIT_FAILED, "Metal geometry upload failed", e, false);
        } finally {
            if (!complete) {
                try {
                    if (indices != null) indices.discard();
                } finally {
                    if (vertices != null) vertices.discard();
                }
            }
        }
    }

    private Binding stage(GpuCommandEncoder encoder, ByteBuffer source, GpuBufferUsage usage) {
        int bytes = source.remaining();
        long aligned = ((long) bytes + 3L) & ~3L;
        try (var staging = stagingRange(usage, aligned)) {
            // A slice also lets a logical Integer.MAX_VALUE-byte view fit Java's mapping limit.
            try (var slice = staging.slice(0, bytes); var map = slice.map(Access.WRITE)) {
                map.bytes().put(source.duplicate());
            }
            if (bytes < aligned) {
                try (var tail = staging.slice(bytes, aligned - bytes); var map = tail.map(Access.WRITE)) {
                    var pad = map.bytes();
                    while (pad.hasRemaining()) pad.put((byte) 0);
                }
            }
            var allocation = destination(usage, aligned);
            try (var target = allocation.slice(0, aligned)) {
                encoder.copy(staging, target);
                var nativeBuffer = device.interop().nativeBuffer(target);
                return new Binding(allocation, new GpuBufferHandle(nativeBuffer.handle()), nativeBuffer.offset(), bytes, usage);
            } catch (RuntimeException | Error e) {
                allocation.close();
                throw e;
            }
        }
    }

    private GpuBuffer stagingRange(GpuBufferUsage usage, long size) {
        GpuBuffer buffer = usage == GpuBufferUsage.VERTEX ? vertexStaging : indexStaging;
        if (buffer == null || buffer.bytes() < size) {
            var replacement = device.allocate(new BufferDescriptor(size, STAGING, Placement.SHARED));
            if (buffer != null) buffer.close();
            buffer = replacement;
            if (usage == GpuBufferUsage.VERTEX) vertexStaging = buffer;
            else indexStaging = buffer;
        }
        return buffer.slice(0, size);
    }

    private void checkOwner() {
        if (Thread.currentThread() != owner) throw new IllegalStateException("Metal upload resources require their owner thread");
    }

    private boolean retains(long bytes) {
        return bytes > MetalDriver.DEDICATED_BYTES && bytes <= maxRetainedBytesPerStream;
    }

    private GpuBuffer destination(GpuBufferUsage usage, long bytes) {
        if (retains(bytes)) {
            var available = retired.remove(usage);
            if (available != null) {
                if (available.bytes() >= bytes) return available;
                available.close();
            }
        }
        return device.allocate(new BufferDescriptor(bytes, GEOMETRY, Placement.PRIVATE));
    }

    private void retire(GpuBufferUsage usage, GpuBuffer allocation) {
        if (!closed && retains(allocation.bytes())) {
            var previous = retired.get(usage);
            if (previous == null || previous.bytes() < allocation.bytes()) {
                retired.put(usage, allocation);
                if (previous != null) previous.close();
                return;
            }
        }
        allocation.close();
    }

    @Override public void close() {
        checkOwner();
        if (!closed) {
            closed = true;
            retired.values().forEach(GpuBuffer::close);
            retired.clear();
            if (vertexStaging != null) vertexStaging.close();
            if (indexStaging != null) indexStaging.close();
        }
    }

    final class Binding implements org.dynamisengine.gpu.api.buffer.GpuBuffer {
        private final GpuBuffer allocation;
        private final GpuBufferHandle handle;
        private final long offsetBytes;
        private final long sizeBytes;
        private final GpuBufferUsage usage;
        private boolean released;

        Binding(GpuBuffer allocation, GpuBufferHandle handle, long offsetBytes, long sizeBytes, GpuBufferUsage usage) {
            this.allocation = allocation;
            this.handle = handle;
            this.offsetBytes = offsetBytes;
            this.sizeBytes = sizeBytes;
            this.usage = usage;
        }

        GpuBuffer allocation() { return allocation; }
        @Override public GpuBufferHandle handle() { return handle; }
        @Override public long offsetBytes() { return offsetBytes; }
        @Override public long sizeBytes() { return sizeBytes; }
        @Override public GpuBufferUsage usage() { return usage; }
        @Override public GpuMemoryLocation memoryLocation() { return GpuMemoryLocation.DEVICE_LOCAL; }

        @Override public void close() {
            checkOwner();
            if (!released) {
                retire(usage, allocation);
                released = true;
            }
        }

        void discard() {
            allocation.close();
            released = true;
        }
    }
}
