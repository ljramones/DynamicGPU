package org.dynamisengine.gpu.kernels;

import java.util.Set;
import java.util.stream.Collectors;
import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertEquals;

class ComputeProvidersTest {
    @Test void discoversBothInstalledBackendsWithoutOpeningDevices() {
        var providers = GpuProvider.installed();
        assertEquals(Set.of(Backend.METAL, Backend.VULKAN),
                providers.stream().map(GpuProvider::backend).collect(Collectors.toSet()));
        assertEquals(2, providers.size());
    }
}
