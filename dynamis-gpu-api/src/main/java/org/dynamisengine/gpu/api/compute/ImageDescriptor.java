package org.dynamisengine.gpu.api.compute;

import java.util.Objects;
import java.util.Set;

/** One mip and one layer. Three-dimensional images have actual depth slices. */
public record ImageDescriptor(Shape shape, int width, int height, int depth, Format format, Set<Usage> usages) {
    public enum Shape { D2, D3 }
    public enum Usage { SAMPLED, STORAGE, TRANSFER_SOURCE, TRANSFER_DESTINATION }
    public enum Format {
        R8_UNORM(1), R8_UINT(1), R32_FLOAT(4), RG16_SNORM(4), RGBA8_UNORM(4), RGBA16_FLOAT(8);
        private final int bytes;
        Format(int bytes) { this.bytes = bytes; }
        public int bytes() { return bytes; }
    }
    public ImageDescriptor {
        Objects.requireNonNull(shape);
        Objects.requireNonNull(format);
        usages = Set.copyOf(usages);
        if (width < 1 || height < 1 || depth < 1 || shape == Shape.D2 && depth != 1 || usages.isEmpty())
            throw new IllegalArgumentException("Invalid image extents or usage");
    }
    public long bytes() {
        return Math.multiplyExact(Math.multiplyExact((long) width * height, depth), format.bytes());
    }
}
