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
