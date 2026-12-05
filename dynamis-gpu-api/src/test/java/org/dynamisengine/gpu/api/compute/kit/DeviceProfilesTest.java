package org.dynamisengine.gpu.api.compute.kit;

import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.Backend;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class DeviceProfilesTest {
    private enum Route { PORTABLE, MEASURED }

    @Test void everyFingerprintFieldParticipatesInExactMatching() {
        var key = new DeviceFingerprint(Backend.METAL, 40, 32, 32, 1024, 32768, Set.of("A"));
        var profiles = new DeviceProfiles<>(Route.PORTABLE, Map.of(key, Route.MEASURED));
        assertEquals(Route.MEASURED, profiles.lookup(key));
        for (var other : List.of(
                new DeviceFingerprint(Backend.VULKAN, 40, 32, 32, 1024, 32768, Set.of("A")),
                new DeviceFingerprint(Backend.METAL, 0, 32, 32, 1024, 32768, Set.of("A")),
                new DeviceFingerprint(Backend.METAL, 40, 16, 32, 1024, 32768, Set.of("A")),
                new DeviceFingerprint(Backend.METAL, 40, 32, 64, 1024, 32768, Set.of("A")),
                new DeviceFingerprint(Backend.METAL, 40, 32, 32, 512, 32768, Set.of("A")),
                new DeviceFingerprint(Backend.METAL, 40, 32, 32, 1024, 65536, Set.of("A")),
                new DeviceFingerprint(Backend.METAL, 40, 32, 32, 1024, 32768, Set.of("A", "B")))) {
            assertEquals(Route.PORTABLE, profiles.lookup(other), other.toString());
        }
    }

    @Test void libraryRegistrationsAndFeatureSetsAreSnapshots() {
        var features = new HashSet<>(Set.of("A"));
        var key = new DeviceFingerprint(Backend.METAL, 40, 32, 32, 1024, 32768, features);
        var registrations = new HashMap<>(Map.of(key, Route.MEASURED));
        var first = new DeviceProfiles<>(Route.PORTABLE, registrations);
        var second = new DeviceProfiles<>("other library", Map.of());
        features.clear();
        registrations.clear();
        assertEquals(Set.of("A"), key.shaderFeatures());
        assertEquals(Route.MEASURED, first.lookup(key));
        assertEquals("other library", second.lookup(key));
    }
}
