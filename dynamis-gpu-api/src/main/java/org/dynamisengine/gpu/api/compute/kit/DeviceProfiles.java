package org.dynamisengine.gpu.api.compute.kit;

import java.util.Collections;
import java.util.Map;
import java.util.Objects;
import java.util.WeakHashMap;
import org.dynamisengine.gpu.api.compute.GpuDevice;

/** A kernel library's immutable registration of typed routing data for measured device fingerprints. */
public final class DeviceProfiles<R> {
    private static final System.Logger LOG = System.getLogger(DeviceProfiles.class.getName());
    private final Map<GpuDevice, R> opened = Collections.synchronizedMap(new WeakHashMap<>());
    private final R portable;
    private final Map<DeviceFingerprint, R> measured;

    public DeviceProfiles(R portable, Map<DeviceFingerprint, R> measured) {
        this.portable = Objects.requireNonNull(portable);
        this.measured = Map.copyOf(measured);
    }

    /** An exact fingerprint match selects its registered route. All other devices use the portable route. */
    public R lookup(DeviceFingerprint fingerprint) {
        return measured.getOrDefault(Objects.requireNonNull(fingerprint), portable);
    }

    /** Resolve and report this library's profile on first use of an open device, on its owning thread. */
    public R forDevice(GpuDevice device) {
        R selected = opened.get(Objects.requireNonNull(device));
        if (selected != null) return selected;
        // GPU devices are thread-confined. Run the capability probe outside the shared map lock.
        DeviceFingerprint fingerprint = DeviceFingerprint.of(device);
        R registered = measured.get(fingerprint);
        selected = registered == null ? portable : registered;
        opened.put(device, selected);
        LOG.log(System.Logger.Level.INFO, () -> "GPU profile matched=" + (registered != null) + " " + fingerprint);
        return selected;
    }
}
