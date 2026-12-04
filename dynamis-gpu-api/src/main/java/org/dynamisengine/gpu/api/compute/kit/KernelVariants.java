package org.dynamisengine.gpu.api.compute.kit;

import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.PipelineDescriptor;
import org.dynamisengine.gpu.api.compute.PipelineLimits;

import java.util.List;

/** Ordered implementations of the same kernel, sharing a dispatch ABI. */
public final class KernelVariants {
    private final List<PipelineDescriptor> candidates;
    private final boolean checkStaging;

    private KernelVariants(List<PipelineDescriptor> candidates, boolean checkStaging) {
        if (candidates.isEmpty()) throw new IllegalArgumentException("At least one implementation is required");
        var first = candidates.getFirst();
        for (var candidate : candidates) {
            if (!first.layout().equals(candidate.layout()) || !first.localSize().equals(candidate.localSize()))
                throw new IllegalArgumentException("Staging variants must share a binding layout and local size");
        }
        this.candidates = List.copyOf(candidates);
        this.checkStaging = checkStaging;
    }

    /** A kernel with one implementation and no staging selection. */
    public static KernelVariants single(PipelineDescriptor descriptor) {
        return new KernelVariants(List.of(descriptor), false);
    }

    /** Most preferred first. Each compiled implementation must fit the available threadgroup memory. */
    public static KernelVariants staging(PipelineDescriptor... preferred) {
        return new KernelVariants(List.of(preferred), true);
    }

    public GpuComputePipeline compile(GpuDevice device) {
        if (!checkStaging) return device.pipeline(candidates.getFirst());
        long limit = device.capabilities().maxGroupSharedBytes();
        var rejected = new java.util.ArrayList<String>();
        for (var descriptor : candidates) {
            GpuComputePipeline pipeline;
            try {
                pipeline = device.pipeline(descriptor);
            } catch (ComputeException e) {
                if (e.code() != ComputeException.Code.UNSUPPORTED) throw e;
                rejected.add(descriptor.kernel().name() + " (" + e.getMessage() + ")");
                continue;
            }
            boolean selected = false;
            try {
                PipelineLimits caps = pipeline.limits();
                selected = caps.sharedMemorySource() == PipelineLimits.SharedMemorySource.COMPILED_PIPELINE
                        && caps.groupSharedBytes() >= 0 && caps.groupSharedBytes() <= limit;
                if (selected) return pipeline;
                rejected.add(descriptor.kernel().name() + " (" + caps.groupSharedBytes() + " bytes, " + caps.sharedMemorySource() + ")");
            } finally {
                if (!selected) pipeline.close();
            }
        }
        throw new ComputeException(ComputeException.Code.UNSUPPORTED, "No staging variant fits " + limit + " bytes: " + rejected);
    }
}
