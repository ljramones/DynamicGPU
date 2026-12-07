package org.dynamisengine.gpu.texture;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract;
import org.dynamisengine.gpu.api.compute.kit.Checks;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.texture.image.ColorSpace;
import org.dynamisengine.texture.image.DecodeLimits;
import org.dynamisengine.texture.image.Image;
import org.dynamisengine.texture.image.PixelFormat;
import org.dynamisengine.texture.image.TextureFormatException;
import org.dynamisengine.texture.ktx2.VkFormat;

/** BC7 level decoding on the device's owner thread. Close after the last submission using this decoder. */
public final class GpuTexture implements AutoCloseable {
    private static final String BC7 = "texture_bc7_decode";
    private static final KernelLibrary KERNELS = KernelLibrary.load(GpuTexture.class, "kernels",
            "kernels.properties", "dynamisgpu.texture.");
    private static final ParameterLayout PARAMS = ParameterLayout.of(KERNELS, BC7);

    /** Stored RGBA8 codes, including the transparent black reserved block, match DynamisTexture byte for byte. */
    public static final AccuracyContract BC7_CONTRACT = new AccuracyContract("BC7 decode",
            List.of("BC7_UNORM_BLOCK or BC7_SRGB_BLOCK"), "uint32", "RGBA8_UNORM",
            AccuracyContract.Order.FIXED, AccuracyContract.Bound.exact(), "BlockDecoder.decode");

    private final GpuDevice device;
    private final GpuComputePipeline bc7;

    private GpuTexture(GpuDevice device) {
        this.device = device;
        bc7 = device.pipeline(KERNELS.pipeline(BC7, List.of(Access.READ, Access.WRITE),
                Set.of(GpuCapabilities.INT32), Set.of()));
    }

    /** Creates the integer decode pipeline on the given compute device. */
    public static GpuTexture create(GpuDevice device) {
        return new GpuTexture(Checks.notNull(device, "device"));
    }

    private static long blockCount(VkFormat format, int width, int height) throws TextureFormatException {
        if (format != VkFormat.BC7_UNORM_BLOCK && format != VkFormat.BC7_SRGB_BLOCK) {
            throw new IllegalArgumentException("BC7 decode requires BC7_UNORM_BLOCK or BC7_SRGB_BLOCK");
        }
        if (width < 1 || height < 1) {
            throw new TextureFormatException(TextureFormatException.Reason.MALFORMED, format.name(), -1,
                    "nonpositive level dimensions");
        }
        var limits = DecodeLimits.DEFAULT;
        if (width > limits.maxWidth() || height > limits.maxHeight() || (long) width * height > limits.maxPixels()) {
            throw new TextureFormatException(TextureFormatException.Reason.LIMIT_EXCEEDED, format.name(), -1,
                    "dimensions exceed decoder limits");
        }
        return (long) Math.ceilDiv(width, 4) * Math.ceilDiv(height, 4);
    }

    /**
     * Records a decode of one level of 16-byte BC7 blocks in row-major order, starting at the beginning
     * of the input buffer or view. Both output offset and row stride count four-byte RGBA texels.
     * The output buffer may have margins and row padding. Keep the resources alive through submission.
     */
    public GpuCommandEncoder encodeDecode(GpuCommandEncoder encoder, VkFormat format, GpuBuffer blocks,
            int width, int height, GpuBuffer out, long outOffset, int rowStride) throws TextureFormatException {
        long count = blockCount(format, width, height);
        if (rowStride < width) throw new IllegalArgumentException("rowStride must cover the level width");
        Checks.range(blocks, 0, count, 16, "blocks");
        Checks.range(out, outOffset, (long) (height - 1) * rowStride + width, 4, "out");
        var params = PARAMS.block().u32("width", width).u32("height", height)
                .u32("outOffset", outOffset).u32("rowStride", rowStride);
        var local = KERNELS.localSize(BC7);
        var groups = new Dimensions(Math.ceilDiv(width, local.x()), Math.ceilDiv(height, local.y()), 1);
        return encoder.dispatch(bc7, Map.of(0, blocks, 1, out), params.bytes(), groups, BC7);
    }

    /** Decodes exactly one level and returns a tightly packed RGBA8 image with the format's colour space. */
    public Image decode(VkFormat format, MemorySegment blocks, int width, int height) throws TextureFormatException {
        long bytes = blockCount(format, width, height) * 16;
        if (blocks.byteSize() != bytes) {
            throw new TextureFormatException(TextureFormatException.Reason.MALFORMED, format.name(), -1,
                    "incorrect level length");
        }
        long stride = (long) width * 4;
        long outBytes = stride * height;
        try (var in = device.allocate(new BufferDescriptor(bytes, Set.of(BufferUsage.STORAGE, BufferUsage.MAP_WRITE),
                     Placement.SHARED, "texture"));
             var out = device.allocate(new BufferDescriptor(outBytes, Set.of(BufferUsage.STORAGE, BufferUsage.MAP_READ),
                     Placement.SHARED, "texture"));
             var encoder = device.encoder()) {
            try (var mapping = in.map(Access.WRITE)) {
                MemorySegment.ofBuffer(mapping.bytes()).copyFrom(blocks);
            }
            encodeDecode(encoder, format, in, width, height, out, 0, width);
            try (var submission = device.queue().submit(encoder)) {
                if (!submission.await(Duration.ofMinutes(5))) {
                    throw new ComputeException(ComputeException.Code.TIMEOUT, "BC7 decode timed out");
                }
            }
            var pixels = Arena.ofAuto().allocate(outBytes, 4);
            try (var mapping = out.map(Access.READ)) {
                pixels.copyFrom(MemorySegment.ofBuffer(mapping.bytes()).asSlice(0, outBytes));
            }
            return new Image(width, height, PixelFormat.RGBA8_UNORM,
                    format.isSrgb() ? ColorSpace.SRGB : ColorSpace.LINEAR, stride, pixels);
        }
    }

    @Override public void close() {
        bc7.close();
    }
}
