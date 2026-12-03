package org.dynamisengine.gpu.metal;

import java.nio.ByteBuffer;
import java.time.Duration;
import java.util.List;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.layout.*;
import org.dynamisengine.gpu.api.upload.GpuGeometryUploadPlan;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "compute.metal.required", matches = "true")
class MetalGpuUploadExecutorTest {
    @Test void readsBackPrivateBuffersAndPreservesPooledOffsetsAndInputWindows() throws Exception {
        var vertices = ByteBuffer.allocateDirect(20);
        for (int i = 0; i < 20; i++) vertices.put(i, (byte) (i + 16));
        vertices.position(4).limit(16);
        var indices = ByteBuffer.wrap(new byte[]{45, 46, 0, 0, 1, 0, 2, 0}).position(2);
        var layout = new VertexLayout(4, List.of(new VertexAttribute(0, 0, VertexFormat.FLOAT1)));
        var draws = List.of(new SubmeshRange(0, 3, 0));
        var indexed = new GpuGeometryUploadPlan(vertices, indices, layout, IndexType.UINT16, draws);
        try (var device = new MetalProvider().adapters().getFirst().open();
             var executor = new MetalGpuUploadExecutor(device)) {
            try (var mesh = executor.upload(indexed);
                 var other = executor.upload(new GpuGeometryUploadPlan(vertices, null, layout, null, draws))) {
                var vertex = (MetalGpuUploadExecutor.Binding) mesh.vertexBuffer();
                var index = (MetalGpuUploadExecutor.Binding) mesh.indexBuffer();
                assertEquals(12, vertex.sizeBytes());
                assertEquals(6, index.sizeBytes());
                assertEquals(draws, mesh.submeshes());
                assertFalse(other.isIndexed());
                assertEquals(indexed.vertexData().position(), vertices.position());
                assertEquals(indices.position(), indexed.indexData().position());
                assertArrayEquals(new byte[]{20,21,22,23,24,25,26,27,28,29,30,31}, read(device, vertex));
                assertArrayEquals(new byte[]{0,0,1,0,2,0,0,0}, read(device, index));
                assertTrue(index.offsetBytes() > 0 || other.vertexBuffer().offsetBytes() > 0);
            }
        }
    }

    @Test void reusesReleasedLargeDestinationsAndKeepsLiveMeshesIndependent() throws Exception {
        int size = (int) MetalDriver.DEDICATED_BYTES + 512;
        var bytes = ByteBuffer.allocateDirect(size);
        var layout = new VertexLayout(4, List.of(new VertexAttribute(0, 0, VertexFormat.FLOAT1)));
        var draws = List.of(new SubmeshRange(0, 3, 0));
        try (var device = new MetalProvider().adapters().getFirst().open();
             var executor = new MetalGpuUploadExecutor(device)) {
            bytes.putInt(0, 10);
            var firstPlan = new GpuGeometryUploadPlan(bytes, null, layout, null, draws);
            try (var first = executor.upload(firstPlan)) {
                var firstHandle = first.vertexBuffer().handle();
                bytes.putInt(0, 20);
                var second = executor.upload(firstPlan);
                var secondHandle = second.vertexBuffer().handle();
                assertNotEquals(firstHandle, secondHandle);
                assertEquals(10, firstWord(device, first));
                assertEquals(20, firstWord(device, second));
                second.close();

                bytes.limit(size - 256).putInt(0, 30);
                var smaller = new GpuGeometryUploadPlan(bytes, null, layout, null, draws);
                long before = device.memoryStats().blockAllocations();
                try (var third = executor.upload(smaller)) {
                    assertEquals(before, device.memoryStats().blockAllocations());
                    assertEquals(secondHandle, third.vertexBuffer().handle());
                    assertEquals(size - 256, third.vertexBuffer().sizeBytes());
                    second.vertexBuffer().close(); // stale handle already returned exactly once
                    assertEquals(30, firstWord(device, third));
                    assertEquals(10, firstWord(device, first));
                }
                executor.close();
                assertEquals(10, firstWord(device, first));
                assertThrows(IllegalStateException.class, () -> executor.upload(smaller));
            }
            assertEquals(0, device.memoryStats().allocations());
        }
    }

    @Test void oversizedRetiredDestinationsRespectTheConfiguredLimit() throws Exception {
        int size = (int) MetalDriver.DEDICATED_BYTES + 256;
        var layout = new VertexLayout(4, List.of(new VertexAttribute(0, 0, VertexFormat.FLOAT1)));
        var plan = new GpuGeometryUploadPlan(ByteBuffer.allocateDirect(size), null, layout, null,
                List.of(new SubmeshRange(0, 3, 0)));
        try (var device = new MetalProvider().adapters().getFirst().open();
             var executor = new MetalGpuUploadExecutor(device, size - 4)) {
            try (var first = executor.upload(plan)) { }
            long before = device.memoryStats().blockAllocations();
            try (var second = executor.upload(plan)) {
                assertEquals(before + 1, device.memoryStats().blockAllocations());
            }
        }
    }

    private int firstWord(GpuDevice device, org.dynamisengine.gpu.api.resource.GpuMeshResource mesh) {
        var binding = (MetalGpuUploadExecutor.Binding) mesh.vertexBuffer();
        try (var word = binding.allocation().slice(0, 4); var encoder = device.encoder()) {
            var read = encoder.download(word);
            try (var submission = device.queue().submit(encoder)) {
                assertTrue(submission.await(Duration.ofSeconds(15)));
                return ByteBuffer.wrap(read.bytes()).getInt();
            }
        }
    }

    private byte[] read(GpuDevice device, MetalGpuUploadExecutor.Binding binding) {
        var range = device.interop().nativeBuffer(binding.allocation());
        assertEquals(range.offset(), binding.offsetBytes());
        assertEquals(range.handle(), binding.handle().value());
        try (var encoder = device.encoder()) {
            var read = encoder.download(binding.allocation());
            try (var submission = device.queue().submit(encoder)) {
                assertTrue(submission.await(Duration.ofSeconds(15)));
                return read.bytes();
            }
        }
    }
}
