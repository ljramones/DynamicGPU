package org.dynamisengine.gpu.bench.ingest.meshforge;

import java.util.List;
import org.dynamisengine.gpu.api.upload.GpuUploadExecutor;
import org.dynamisengine.gpu.bench.ingest.DefaultGeometryUploadValidation;
import org.dynamisengine.gpu.meshforge.PackedMeshUploads;
import org.dynamisengine.gpu.metal.MetalGpuUploadExecutor;
import org.dynamisengine.gpu.metal.MetalProvider;
import org.dynamisengine.gpu.vulkan.upload.VulkanGpuUploadExecutor;
import org.dynamisengine.meshforge.api.Meshes;
import org.dynamisengine.meshforge.api.Packers;
import org.dynamisengine.meshforge.core.mesh.MeshData;
import org.dynamisengine.meshforge.pack.packer.RuntimeMeshPacker;
import org.dynamisengine.meshforge.pack.packer.RuntimePackWorkspace;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import static org.junit.jupiter.api.Assertions.*;

class PackedMeshUploadHardwareTest {
  @Test
  @EnabledIfSystemProperty(named = "meshforge.upload.backend", matches = "metal")
  void uploadsOwnedAndBorrowedOnMetal() throws Exception {
    try (var device = new MetalProvider().adapters().getFirst().open();
         var executor = new MetalGpuUploadExecutor(device)) {
      check(executor);
    }
  }

  @Test
  @EnabledIfSystemProperty(named = "meshforge.upload.backend", matches = "vulkan")
  void uploadsOwnedAndBorrowedOnVulkan() throws Exception {
    VulkanLoaderBootstrap.bootstrap();
    try (var ctx = VulkanHarnessContext.create()) {
      for (var mode : List.of(VulkanGpuUploadExecutor.UploadPathMode.SIMPLE,
                              VulkanGpuUploadExecutor.UploadPathMode.OPTIMIZED)) {
        try (var executor = new VulkanGpuUploadExecutor(ctx.device(), ctx.physicalDevice(),
            ctx.commandPool(), ctx.graphicsQueue(), mode)) {
          check(executor);
        }
      }
    }
  }

  private static void check(GpuUploadExecutor executor) throws Exception {
    var triangle = Meshes.builder(org.dynamisengine.meshforge.core.topology.Topology.TRIANGLES)
        .vertex(0, 0, 0).vertex(1, 0, 0).vertex(0, 1, 0).triangle(0, 1, 2).build();
    var empty = new MeshData(triangle.topology(), triangle.schema(), 3, new int[0], List.of());
    var unindexed = new MeshData(triangle.topology(), triangle.schema(), 3, null, List.of());
    var validator = new DefaultGeometryUploadValidation();
    var workspace = new RuntimePackWorkspace();
    var emptyMesh = new MeshData(triangle.topology(), triangle.schema(), 0, new int[0], List.of());
    var emptyNonIndexed = new MeshData(triangle.topology(), triangle.schema(), 0, null, List.of());
    for (var mesh : List.of(triangle, empty, unindexed, emptyMesh, emptyNonIndexed)) {
      var borrowed = RuntimeMeshPacker.packInto(mesh, Packers.realtimeWithMeshlets(), workspace);
      for (var input : List.of(borrowed, borrowed.copy())) {
        var plan = PackedMeshUploads.borrowPlan(input);
        try (var resource = executor.upload(plan)) {
          validator.validateUploadedResource(plan, resource, validator.validatePlan(plan));
          assertEquals(mesh.indicesOrNull() != null, resource.isIndexed());
          if (mesh.vertexCount() == 0) {
            assertNull(resource.vertexBuffer());
            assertNull(resource.indexBuffer());
            assertTrue(resource.submeshes().isEmpty());
          } else if (mesh == triangle) {
            assertEquals(8, resource.indexBuffer().sizeBytes());
            assertEquals(3, resource.submeshes().getFirst().indexCount());
          } else if (mesh == empty) {
            assertTrue(resource.submeshes().isEmpty());
            assertNull(resource.indexBuffer());
          } else {
            assertEquals(3, resource.submeshes().getFirst().indexCount());
          }
        }
      }
    }
  }
}
