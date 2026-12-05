package org.dynamisengine.gpu.api.compute.kit;

import java.util.Map;
import java.util.Objects;

/** A kernel library's immutable registration of typed routing data for measured device fingerprints. */
public final class DeviceProfiles<R> {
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
}
