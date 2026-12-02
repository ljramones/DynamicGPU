package org.dynamisengine.gpu.noise;

import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

@EnabledIfSystemProperty(named = "compute.vulkan.required", matches = "true")
@EnabledIfSystemProperty(named = "noise.benchmark", matches = "true")
class VulkanGpuNoiseBenchmarkTest extends GpuNoiseBenchmark {
    @Override protected GpuProvider provider() { return new org.dynamisengine.gpu.vulkan.compute.VulkanProvider(); }
}
