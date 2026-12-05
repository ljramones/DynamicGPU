package org.dynamisengine.gpu.kernels;

import java.util.Set;
import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.KernelLibrary;

/** Manifest containing the general data-parallel kernels. */
final class GeneralKernels {
    static final KernelLibrary LIBRARY = KernelLibrary.load(GeneralKernels.class, "kernels", "kernels.properties",
            "dynamisgpu.kernels.");
    static Set<String> exactFeatures(GpuDevice device) {
        return device.adapter().backend() == Backend.VULKAN
                ? Set.of(GpuCapabilities.FUSED_FMA, GpuCapabilities.SIGNED_ZERO_INF_NAN_PRESERVE_FP32)
                : Set.of(GpuCapabilities.FUSED_FMA);
    }

    private GeneralKernels() {}
}
