package org.dynamisengine.gpu.api.compute;

/** Device-owned resource. Retain a handle until external renderer work using it completes. */
public interface GpuImage extends AutoCloseable {
    GpuDevice device();
    ImageDescriptor descriptor();
    GpuImage retain();
    @Override void close();
}
