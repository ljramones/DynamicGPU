package org.dynamisengine.gpu.texture;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.SegmentAllocator;
import java.time.Duration;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.texture.image.*;

final class MipBuffers {
    private MipBuffers() {}

    static GpuBuffer shared(GpuDevice device, long bytes, BufferUsage mapping) {
        return device.allocate(new BufferDescriptor((bytes + 3) & ~3L, Set.of(BufferUsage.STORAGE, mapping,
                BufferUsage.TRANSFER_SOURCE, BufferUsage.TRANSFER_DESTINATION), Placement.SHARED, "texture"));
    }

    static void submit(GpuDevice device, GpuCommandEncoder e) {
        try (var sub = device.queue().submit(e)) {
            if (!sub.await(Duration.ofMinutes(5))) throw new ComputeException(ComputeException.Code.TIMEOUT, "mip timeout");
        }
    }

    // GpuMapping uses ByteBuffer. Map bounded slices so levels can exceed 2 GiB.
    static void transfer(GpuBuffer buffer, long offset, MemorySegment host, Access access) {
        for (long at = 0; at < host.byteSize();) {
            long n = Math.min(1L << 29, host.byteSize() - at);
            try (var view = buffer.slice(offset + at, n); var mapping = view.map(access)) {
                var gpu = MemorySegment.ofBuffer(mapping.bytes());
                var part = host.asSlice(at, n);
                if (access == Access.WRITE) gpu.copyFrom(part);
                else part.copyFrom(gpu);
            }
            at += n;
        }
    }

    static void upload(GpuBuffer dest, Image image) {
        long row = (long) image.width() * image.format().bytesPerPixel();
        if (row == image.rowStride()) {
            transfer(dest, 0, image.pixels().asSlice(0, row * image.height()), Access.WRITE);
        } else {
            for (int y = 0; y < image.height(); y++)
                transfer(dest, y * row, image.pixels().asSlice(y * image.rowStride(), row), Access.WRITE);
        }
    }

    static Image read(GpuBuffer buffer, int w, int h, PixelFormat format, ColorSpace space, SegmentAllocator owner) {
        long row = (long) w * format.bytesPerPixel();
        var pixels = owner.allocate(row * h, 4);
        transfer(buffer, 0, pixels, Access.READ);
        return new Image(w, h, format, space, row, pixels);
    }
}
