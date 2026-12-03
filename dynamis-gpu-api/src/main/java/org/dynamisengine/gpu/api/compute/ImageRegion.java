package org.dynamisengine.gpu.api.compute;

/** Image subregion and the byte layout inside the staging buffer. */
public record ImageRegion(int x, int y, int z, int width, int height, int depth,
                          long offset, int rowPitch, int slicePitch) {
    public static ImageRegion full(ImageDescriptor d) {
        int row = Math.multiplyExact(d.width(), d.format().bytes());
        return new ImageRegion(0, 0, 0, d.width(), d.height(), d.depth(), 0, row, Math.multiplyExact(row, d.height()));
    }
    public void validate(ImageDescriptor d, long bufferOffset, long bufferBytes) {
        int texel = d.format().bytes();
        long rowBytes = (long) width * texel;
        if (x < 0 || y < 0 || z < 0 || width < 1 || height < 1 || depth < 1 ||
                x > d.width() - width || y > d.height() - height || z > d.depth() - depth ||
                rowPitch < rowBytes || rowPitch % texel != 0 || slicePitch < (long) rowPitch * height ||
                slicePitch % rowPitch != 0 || offset < 0 || offset > bufferBytes ||
                (bufferOffset + offset) % Math.max(4, texel) != 0)
            throw new ComputeException(ComputeException.Code.INVALID_ARGUMENT, "Invalid image region, pitch or staging offset");
        long used = (long) (depth - 1) * slicePitch + (long) (height - 1) * rowPitch + rowBytes;
        if (used > bufferBytes - offset)
            throw new ComputeException(ComputeException.Code.INVALID_ARGUMENT, "Image transfer exceeds staging range");
    }
}
