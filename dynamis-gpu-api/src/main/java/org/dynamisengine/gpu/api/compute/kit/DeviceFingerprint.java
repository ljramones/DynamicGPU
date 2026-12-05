package org.dynamisengine.gpu.api.compute.kit;

import java.util.Objects;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.GpuDevice;

/** Reported device characteristics used to identify measured kernel routes. Zero denotes an unknown core count. */
public record DeviceFingerprint(Backend backend, int coreCount, int minSubgroupSize, int maxSubgroupSize,
                                int maxGroupThreads, long maxGroupSharedBytes, Set<String> shaderFeatures) {
    public DeviceFingerprint {
        Objects.requireNonNull(backend);
        shaderFeatures = Set.copyOf(shaderFeatures);
    }

    /** Includes the shader features measured on the open device. Call on the device's owning thread. */
    public static DeviceFingerprint of(GpuDevice device) {
        var adapter = device.adapter();
        var caps = device.capabilities();
        return new DeviceFingerprint(adapter.backend(), adapter.coreCount(), caps.minSubgroupSize(),
                caps.maxSubgroupSize(), caps.maxGroupThreads(), caps.maxGroupSharedBytes(), caps.shaderFeatures());
    }
}
