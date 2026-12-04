package org.dynamisengine.gpu.api.compute;

import org.dynamisengine.gpu.api.compute.kit.KernelVariants;
import org.dynamisengine.gpu.api.compute.spi.SpirvModule;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class VulkanStagingSelectionTest {
    // Workgroup float[(SpecId 7 + 1)]. The default is 3, so the declaration occupies 16 bytes.
    static byte[] shader() {
        int[] words = {0x07230203, 0x10000, 0, 10, 0,
                4 << 16 | 71, 3, 1, 7, 4 << 16 | 21, 1, 32, 0, 3 << 16 | 22, 2, 32,
                4 << 16 | 50, 1, 3, 3, 4 << 16 | 43, 1, 4, 1, 6 << 16 | 52, 1, 5, 128, 3, 4,
                4 << 16 | 28, 6, 2, 5, 4 << 16 | 32, 7, 4, 6, 4 << 16 | 59, 7, 8, 4};
        var bytes = ByteBuffer.allocate(words.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asIntBuffer().put(words);
        return bytes.array();
    }

    static PipelineDescriptor variant(String name, int elementsMinusOne) {
        return new PipelineDescriptor(new KernelBundle(name, "1", Map.of(Backend.VULKAN,
                new KernelBundle.Executable(KernelBundle.Format.SPIRV, shader()))), "main", new BindingLayout(List.of(), 0),
                new Dimensions(1, 1, 1), Map.of(7, elementsMinusOne), Set.of(), Set.of());
    }

    static final class Device implements GpuDevice, GpuAdapter {
        final List<String> created = new ArrayList<>(), released = new ArrayList<>();
        long fastBytes = -1;
        boolean failFast;
        public Backend backend() { return Backend.VULKAN; }
        public GpuDevice open() { return this; }
        public GpuAdapter adapter() { return this; }
        public String id() { return "staging-test"; }
        public String name() { return id(); }
        public GpuCapabilities capabilities() {
            return new GpuCapabilities(65536,65536,16,4,128,new Dimensions(64,1,1),64,
                    new Dimensions(64,1,1), Set.of(),Set.of(),false,1,1,1024);
        }
        public GpuComputePipeline pipeline(PipelineDescriptor descriptor) {
            String name = descriptor.kernel().name();
            created.add(name);
            if (name.equals("fast") && failFast) throw new ComputeException(ComputeException.Code.NATIVE_ERROR,"creation failed");
            return new GpuComputePipeline() {
                public PipelineLimits limits() {
                    return name.equals("fast") && fastBytes >= 0
                            ? new PipelineLimits(64, 1, fastBytes, PipelineLimits.SharedMemorySource.COMPILED_PIPELINE)
                            : new PipelineLimits(64, 1, -1, PipelineLimits.SharedMemorySource.UNKNOWN);
                }
                public void close() { released.add(name); }
                public PipelineDescriptor descriptor() { return descriptor; }
                public GpuDevice device() { return Device.this; }
            };
        }
        public GpuBuffer allocate(BufferDescriptor d) { throw new UnsupportedOperationException(); }
        public GpuCommandEncoder encoder() { throw new UnsupportedOperationException(); }
        public GpuQueue queue() { throw new UnsupportedOperationException(); }
        public void close() {}
    }

    @Test void declaredOversizeSkipsCreationAndExactFitSelectsFast() {
        var device = new Device();
        try (var p = KernelVariants.staging(variant("fast",256),variant("compact",3)).compile(device)) {
            assertEquals("compact", p.descriptor().kernel().name());
            assertEquals(List.of("compact"), device.created);
        }
        device.created.clear();
        try (var p = KernelVariants.staging(variant("fast",255),variant("compact",3)).compile(device)) {
            assertEquals("fast",p.descriptor().kernel().name());
            assertEquals(List.of("fast"), device.created);
        }
    }

    @Test void reportedOversizeClosesFastBeforeSelectingCompact() {
        var device = new Device();
        device.fastBytes = 1025;
        try (var p = KernelVariants.staging(variant("fast",3),variant("compact",1)).compile(device)) {
            assertEquals(List.of("fast"), device.released);
            assertEquals("compact",p.descriptor().kernel().name());
        }
    }
    @Test void creationFailureReportsTheSelectedFallbackOnlyOnce() {
        var device = new Device();
        device.failFast = true;
        var variants = KernelVariants.staging(variant("fast",3),variant("compact",1));
        for (int i = 0; i < 2; i++) {
            try (var p = variants.compile(device)) { assertEquals("compact", p.descriptor().kernel().name()); }
        }
        assertEquals(List.of(new KernelVariants.CreationFallback("fast", "compact", "creation failed")),
                KernelVariants.creationFallbacks(device));
    }

    @Test void forcedCandidatesStillRespectTheBudget() {
        var device = new Device();
        var fast = variant("fast", 255);
        var compact = variant("compact", 7);
        for (var descriptor : List.of(fast, compact)) {
            try (var selected = KernelVariants.staging(descriptor).compile(device)) {
                assertSame(descriptor, selected.descriptor());
            }
        }
        assertThrows(ComputeException.class, () -> KernelVariants.staging(variant("too large",256)).compile(device));
        assertEquals(List.of("fast","compact"), device.created);
        assertTrue(KernelVariants.creationFallbacks(device).isEmpty());
    }

    @Test void specializedExpressionUsesSpecIdRatherThanResultId() {
        assertEquals(16, SpirvModule.workgroupBytes(shader()));
        assertEquals(1024, SpirvModule.workgroupBytes(shader(), Map.of(7, 255, 3, 8)));
    }
}
