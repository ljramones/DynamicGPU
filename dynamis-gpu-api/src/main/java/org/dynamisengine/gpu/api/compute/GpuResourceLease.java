package org.dynamisengine.gpu.api.compute;

import java.util.ArrayList;
import java.util.List;

/** Holds resources referenced by an external draw. Close on the owner thread after its completion fence signals. */
public final class GpuResourceLease implements AutoCloseable {
    private final List<AutoCloseable> owners = new ArrayList<>();
    private boolean closed;
    private void check() { if (closed) throw new IllegalStateException("Resource lease is closed"); }
    public void retain(GpuImage image) { check(); owners.add(image.retain()); }
    public void retain(GpuSampler sampler) { check(); owners.add(sampler.retain()); }
    public void retain(GpuBuffer buffer) { check(); owners.add(buffer.slice(0, buffer.bytes())); }
    @Override public void close() {
        while (!owners.isEmpty()) {
            try { owners.getLast().close(); }
            catch (RuntimeException ex) { throw ex; }
            catch (Exception ex) { throw new IllegalStateException(ex); }
            owners.removeLast();
        }
        closed = true;
    }
}
