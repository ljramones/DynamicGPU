package org.dynamisengine.gpu.metal;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.dynamisengine.gpu.api.compute.ComputeException;
import org.junit.jupiter.api.Test;

/** macOS 15 is the minimum for native Metal; earlier releases are refused with a typed error, never degraded. */
class MetalNativeVersionTest {
    @Test void macOs15AndLaterAreAccepted() {
        for (String version : new String[]{"15.0", "15.7.1", "26.1", "27.0.1"})
            assertDoesNotThrow(() -> MetalNative.requireMinimumMacOs(version), version);
    }

    @Test void earlierOrUnreadableVersionsAreRefused() {
        for (String version : new String[]{"14.7.1", "13.0", "10.15.7", "", "unknown"}) {
            var error = assertThrows(ComputeException.class, () -> MetalNative.requireMinimumMacOs(version), version);
            assertEquals(ComputeException.Code.UNAVAILABLE, error.code());
            assertTrue(error.getMessage().contains("macOS 15 or later"), error.getMessage());
        }
    }
}
