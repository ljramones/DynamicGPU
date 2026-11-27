package org.dynamisengine.gpu.primitives;

import org.dynamisengine.gpu.api.compute.*;

/** Test-only device view for RoPE. Each status handle covers a distinct retained allocation.
 * The fixture submits and awaits one token at a time before reusing the slots. */
final class Step9RopeResources implements GpuDevice {
    private static final BufferDescriptor STATUS = KernelErrors.descriptor().withLabel("rope-errors");
    private final GpuDevice device;
    private final GpuBuffer[] errors;
    private int next;

    Step9RopeResources(GpuDevice device, int count) {
        this.device = device;
        errors = new GpuBuffer[count];
        try {
            for (int i = 0; i < count; i++) errors[i] = device.allocate(STATUS);
        } catch (RuntimeException | Error failure) {
            close();
            throw failure;
        }
    }

    @Override public GpuBuffer allocate(BufferDescriptor descriptor) {
        if (!"rope-errors".equals(descriptor.label())) return device.allocate(descriptor);
        if (next >= errors.length || !STATUS.equals(descriptor)) throw new AssertionError("Unexpected RoPE allocation: " + descriptor);
        return errors[next++].slice(0, KernelErrors.BYTES);
    }

    void finishRecording() {
        if (next != errors.length) throw new AssertionError("Expected " + errors.length + " RoPE allocations, got " + next);
        next = 0;
    }

    @Override public GpuAdapter adapter() { return device.adapter(); }
    @Override public GpuComputePipeline pipeline(PipelineDescriptor d) { return device.pipeline(d); }
    @Override public GpuCommandEncoder encoder() { return device.encoder(); }
    @Override public GpuQueue queue() { return device.queue(); }
    @Override public void close() { for (var b : errors) if (b != null) b.close(); }
}
