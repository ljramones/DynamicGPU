package org.dynamisengine.gpu.api.compute;
public interface GpuAdapter {
    Backend backend();
    String id();
    String name();
    /** Vendor-reported GPU core count for this adapter, or zero if unknown. Counts are architecture-specific. */
    default int coreCount() { return 0; }
    GpuCapabilities capabilities();
    GpuDevice open();
}
