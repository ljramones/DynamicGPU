package org.dynamisengine.gpu.texture;

import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

@EnabledIfSystemProperty(named = "compute.vulkan.required", matches = "true")
class VulkanMipTest extends MipConformance {
    @Override GpuProvider provider() { return new org.dynamisengine.gpu.vulkan.compute.VulkanProvider(); }
}
