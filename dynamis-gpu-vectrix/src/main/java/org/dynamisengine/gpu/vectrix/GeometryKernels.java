package org.dynamisengine.gpu.vectrix;

import org.dynamisengine.gpu.api.compute.KernelLibrary;

final class GeometryKernels {
    static final KernelLibrary LIBRARY = KernelLibrary.load(GeometryKernels.class, "kernels", "kernels.properties", "dynamisgpu.geometry.");

    private GeometryKernels() {}
}
