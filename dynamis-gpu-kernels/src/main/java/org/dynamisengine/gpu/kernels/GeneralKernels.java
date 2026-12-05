package org.dynamisengine.gpu.kernels;

import org.dynamisengine.gpu.api.compute.KernelLibrary;

/** Manifest containing the general data-parallel kernels. */
final class GeneralKernels {
    static final KernelLibrary LIBRARY = KernelLibrary.load(GeneralKernels.class, "kernels", "kernels.properties",
            "dynamisgpu.kernels.");
    private GeneralKernels() {}
}
