package org.dynamisengine.gpu.api.compute;
/** Closing a handle leaves its slices and recorded/submitted uses alive independently. */
public interface GpuBuffer extends AutoCloseable {
    long bytes();
    long offset();
    GpuDevice device();
    BufferDescriptor descriptor();
    /** True when both handles refer to the same backing allocation, including disjoint slices.
     * Implementations that expose aliases must compare the underlying storage identity. */
    default boolean sharesStorageWith(GpuBuffer other) { return this == other; }

    /** True when the two allocation-relative byte ranges share at least one byte. */
    default boolean overlaps(GpuBuffer other) {
        return other != null && sharesStorageWith(other)
                && offset() < other.offset() + other.bytes() && other.offset() < offset() + bytes();
    }
    BufferSlice slice(long offset, long bytes);
    GpuMapping map(Access access);
    @Override void close();
}
