package org.dynamisengine.gpu.api.compute.kit;

import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.PipelineDescriptor;
import org.dynamisengine.gpu.api.compute.PipelineLimits;

import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.KernelBundle;
import org.dynamisengine.gpu.api.compute.spi.SpirvModule;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;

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

    /**
     * A preferred implementation was not used and a lower-priority one was selected: its creation failed, or its compiled
     * group-shared memory doesn't fit the device (under Metal shader validation, the instrumented size, about twice the
     * kernel's). Recorded on every backend, so a run that substitutes a variant says so.
     */
    public record CreationFallback(String preferred, String selected, String reason) {}
    private static final Map<GpuDevice, Map<String, CreationFallback>> FALLBACKS = new WeakHashMap<>();
    private static final System.Logger LOG = System.getLogger(KernelVariants.class.getName());

    /** One telemetry event per failed pipeline identity on this device. */
    public static synchronized List<CreationFallback> creationFallbacks(GpuDevice device) {
        return List.copyOf(FALLBACKS.getOrDefault(device, Map.of()).values());
    }

    private static synchronized void report(GpuDevice device, PipelineDescriptor failed, PipelineDescriptor used, String reason) {
        var events = FALLBACKS.computeIfAbsent(device, ignored -> new LinkedHashMap<>());
        var event = new CreationFallback(failed.kernel().name(), used.kernel().name(), reason);
        String key = failed.cacheIdentity(device.adapter().backend(), device.adapter().id());
        if (events.putIfAbsent(key, event) == null)
            LOG.log(System.Logger.Level.WARNING, "Staging pipeline {0} was not used on {1}; using {2}. {3}",
                    event.preferred(), device.adapter().id(), event.selected(), event.reason());
    }

    private static String validationNote(GpuDevice device) {
        return device.adapter().backend() == Backend.METAL && "1".equals(System.getenv("MTL_SHADER_VALIDATION"))
                ? " (Metal shader validation is on: it instruments the kernel and about doubles its group-shared memory)" : "";
    }

    public GpuComputePipeline compile(GpuDevice device) {
        if (!checkStaging) return device.pipeline(candidates.getFirst());
        long limit = device.capabilities().maxGroupSharedBytes();
        boolean vulkan = device.adapter().backend() == Backend.VULKAN;
        var rejected = new ArrayList<String>();
        var failures = new LinkedHashMap<PipelineDescriptor, String>();
        for (var descriptor : candidates) {
            long declared = -1;
            if (vulkan) {
                var shader = descriptor.kernel().executables().get(Backend.VULKAN);
                if (shader == null || shader.format() != KernelBundle.Format.SPIRV) continue;
                try {
                    declared = SpirvModule.workgroupBytes(shader.bytes(), descriptor.specialization());
                } catch (IllegalArgumentException | ArithmeticException ex) {
                    rejected.add(descriptor.kernel().name() + " (unknown Vulkan workgroup size: " + ex.getMessage() + ")");
                    continue;
                }
                if (declared > limit) {
                    rejected.add(descriptor.kernel().name() + " (declares " + declared + " bytes)");
                    failures.put(descriptor, "declares " + declared + " bytes of group-shared memory; the device allows " + limit);
                    continue;
                }
            }
            GpuComputePipeline pipeline;
            try {
                pipeline = device.pipeline(descriptor);
            } catch (ComputeException e) {
                // RESOURCE_EXHAUSTED: the compiled kernel's group-shared memory doesn't fit (checked at creation on every
                // backend), so the next, smaller variant is tried.
                boolean creationFailure = (vulkan && e.code() == ComputeException.Code.NATIVE_ERROR)
                        || e.code() == ComputeException.Code.RESOURCE_EXHAUSTED;
                if (!creationFailure && e.code() != ComputeException.Code.UNSUPPORTED) throw e;
                failures.put(descriptor, e.getMessage() + validationNote(device));
                rejected.add(descriptor.kernel().name() + " (" + e.getMessage() + ")");
                continue;
            }
            boolean selected = false;
            try {
                PipelineLimits caps = pipeline.limits();
                long required = caps.sharedMemorySource() == PipelineLimits.SharedMemorySource.COMPILED_PIPELINE
                        && caps.groupSharedBytes() >= 0 ? caps.groupSharedBytes() : declared;
                if (required >= 0 && required <= limit) {
                    failures.forEach((failed, reason) -> report(device, failed, descriptor, reason));
                    selected = true;
                    return pipeline;
                }
                rejected.add(descriptor.kernel().name() + " (" + caps.groupSharedBytes() + " bytes, " + caps.sharedMemorySource() + ")");
                failures.put(descriptor, "the compiled pipeline needs " + caps.groupSharedBytes() + " bytes of group-shared memory ("
                        + caps.sharedMemorySource() + "); the device allows " + limit + validationNote(device));
            } finally {
                if (!selected) pipeline.close();
            }
        }
        throw new ComputeException(ComputeException.Code.UNSUPPORTED, "No staging variant fits " + limit + " bytes: " + rejected);
    }
}
