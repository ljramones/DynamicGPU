package org.dynamisengine.gpu.api.compute;

/** Device-owned resource. Retain a handle until external renderer work using it completes. */
public interface GpuSampler extends AutoCloseable {
    GpuDevice device();
    SamplerDescriptor descriptor();
    GpuSampler retain();
    @Override void close();
}
