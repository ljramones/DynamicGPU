package org.dynamisengine.gpu.bench.ingest.meshforge;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Objects;
import org.dynamisengine.gpu.api.upload.GpuGeometryUploadPlan;
import org.dynamisengine.gpu.meshforge.PackedMeshUploads;
import org.dynamisengine.gpu.bench.ingest.GpuGeometryUploadPlanSupplier;

/**
 * MeshForge-backed plan supplier for one fixture path.
 */
public final class MeshForgeFixturePlanSupplier implements GpuGeometryUploadPlanSupplier {
  private final Path sourceMesh;

  public MeshForgeFixturePlanSupplier(Path sourceMesh) {
    this.sourceMesh = Objects.requireNonNull(sourceMesh, "sourceMesh");
  }

  @Override
  public GpuGeometryUploadPlan get() {
    try {
      var loaded = MeshFixture.load(MeshFixture.preferredInput(sourceMesh));
      return PackedMeshUploads.borrowPlan(loaded);
    } catch (IOException e) {
      throw new IllegalStateException("Failed loading fixture: " + sourceMesh, e);
    }
  }
}
