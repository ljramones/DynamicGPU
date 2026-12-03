package org.dynamisengine.gpu.api.compute;

import java.time.Duration;
import java.util.Arrays;
import java.util.Set;

/** Whole-image byte transfers. Uploads can share an encoder with other work. */
public final class GpuImages {
    private GpuImages() { }

    public static void upload(GpuCommandEncoder encoder, GpuImage image, byte[] pixels) {
        ImageDescriptor d = image.descriptor();
        if (d.bytes() != pixels.length) throw new IllegalArgumentException("Pixel bytes must match the full image");
        try (var staging = image.device().allocate(new BufferDescriptor(pixels.length,
                Set.of(BufferUsage.MAP_WRITE, BufferUsage.TRANSFER_SOURCE), Placement.SHARED, "image upload"))) {
            try (var mapping = staging.map(Access.WRITE)) { mapping.bytes().put(pixels); }
            encoder.copyToImage(staging, image, ImageRegion.full(d));
        }
    }

    /** Synchronous diagnostic readback. Rendering can encode copyFromImage directly. */
    public static byte[] readback(GpuImage image, Duration timeout) {
        GpuDevice device = image.device();
        int bytes = Math.toIntExact(image.descriptor().bytes());
        long padded = (bytes + 3L) & ~3L;
        try (var staging = device.allocate(new BufferDescriptor(padded, Set.of(BufferUsage.TRANSFER_SOURCE,
                BufferUsage.TRANSFER_DESTINATION), Placement.SHARED, "image readback")); var encoder = device.encoder()) {
            encoder.copyFromImage(image, staging, ImageRegion.full(image.descriptor()));
            var read = encoder.download(staging);
            try (var job = device.queue().submit(encoder)) {
                if (!job.await(timeout)) throw new ComputeException(ComputeException.Code.TIMEOUT, "Image readback timed out");
                byte[] result = read.bytes();
                return result.length == bytes ? result : Arrays.copyOf(result, bytes);
            }
        }
    }
}
