package org.dynamisengine.gpu.bench.ingest.meshforge;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Objects;
import org.dynamisengine.gpu.api.error.GpuException;
import org.dynamisengine.gpu.api.resource.GpuMeshResource;
import org.dynamisengine.gpu.api.upload.GpuGeometryUploadPlan;
import org.dynamisengine.gpu.meshforge.PackedMeshUploads;
import org.dynamisengine.gpu.api.upload.GpuUploadExecutor;
import org.dynamisengine.gpu.bench.ingest.GeometryUploadValidation;
import org.dynamisengine.gpu.bench.ingest.ValidationSummary;

/**
 * Real MeshForge -> DynamisGPU ingestion runner with segmented timing.
 */
public final class MeshForgeIngestionHarnessRunner {
  private final GpuUploadExecutor uploadExecutor;
  private final GeometryUploadValidation validation;
  private final String uploadMode;
  private final String completionMode;

  public MeshForgeIngestionHarnessRunner(
      GpuUploadExecutor uploadExecutor,
      GeometryUploadValidation validation,
      String uploadMode,
      String completionMode) {
    this.uploadExecutor = Objects.requireNonNull(uploadExecutor, "uploadExecutor");
    this.validation = Objects.requireNonNull(validation, "validation");
    this.uploadMode = Objects.requireNonNull(uploadMode, "uploadMode");
    this.completionMode = Objects.requireNonNull(completionMode, "completionMode");
  }

  public MeshForgeIngestionRunReport run(String fixtureName, Path sourceMesh)
      throws IOException, GpuException {
    Objects.requireNonNull(fixtureName, "fixtureName");
    Objects.requireNonNull(sourceMesh, "sourceMesh");

    Path input = MeshFixture.preferredInput(sourceMesh);
    MeshFixture.load(input); // Warm the file and JIT before measuring the same input.

    long totalStart = System.nanoTime();
    long loadStart = System.nanoTime();
    var loaded = MeshFixture.load(input);
    long loadEnd = System.nanoTime();

    long bridgeStart = System.nanoTime();
    GpuGeometryUploadPlan plan = PackedMeshUploads.borrowPlan(loaded);
    ValidationSummary summary = validation.validatePlan(plan);
    long bridgeEnd = System.nanoTime();

    long uploadStart = System.nanoTime();
    try (GpuMeshResource resource = uploadExecutor.upload(plan)) {
      validation.validateUploadedResource(plan, resource, summary);
    }
    long uploadEnd = System.nanoTime();
    long totalEnd = System.nanoTime();
    long uploadedBytes = totalPlanBytes(plan);
    Double uploadGbps = toUploadGbps(uploadedBytes, uploadEnd - uploadStart);

    return new MeshForgeIngestionRunReport(
        fixtureName,
        MeshForgeIngestionStatus.FULL_SUCCESS,
        MeshFixture.isCooked(input) ? "mgi" : "pack",
        new MeshForgeIngestionTiming(
            loadEnd - loadStart,
            bridgeEnd - bridgeStart,
            uploadEnd - uploadStart,
            totalEnd - totalStart),
        summary,
        uploadMode,
        completionMode,
        uploadedBytes,
        uploadGbps,
        null);
  }

  public MeshForgeIngestionRunReport runPreuploadOnly(
      String fixtureName, Path sourceMesh, String blockedReason) throws IOException {
    Objects.requireNonNull(fixtureName, "fixtureName");
    Objects.requireNonNull(sourceMesh, "sourceMesh");
    Objects.requireNonNull(blockedReason, "blockedReason");

    Path input = MeshFixture.preferredInput(sourceMesh);
    MeshFixture.load(input); // Warm the file and JIT before measuring the same input.

    long totalStart = System.nanoTime();
    long loadStart = System.nanoTime();
    var loaded = MeshFixture.load(input);
    long loadEnd = System.nanoTime();

    long bridgeStart = System.nanoTime();
    GpuGeometryUploadPlan plan = PackedMeshUploads.borrowPlan(loaded);
    ValidationSummary summary = validation.validatePlan(plan);
    long bridgeEnd = System.nanoTime();
    long totalEnd = System.nanoTime();
    long uploadedBytes = totalPlanBytes(plan);

    return new MeshForgeIngestionRunReport(
        fixtureName,
        MeshForgeIngestionStatus.PREUPLOAD_SUCCESS_UPLOAD_BLOCKED,
        MeshFixture.isCooked(input) ? "mgi" : "pack",
        new MeshForgeIngestionTiming(
            loadEnd - loadStart,
            bridgeEnd - bridgeStart,
            -1L,
            totalEnd - totalStart),
        summary,
        uploadMode,
        completionMode,
        uploadedBytes,
        null,
        blockedReason);
  }

  private static long totalPlanBytes(GpuGeometryUploadPlan plan) {
    long total = plan.vertexData().remaining();
    if (plan.indexData() != null) {
      total += plan.indexData().remaining();
    }
    return total;
  }

  private static Double toUploadGbps(long uploadedBytes, long nanos) {
    if (uploadedBytes <= 0L || nanos <= 0L) {
      return null;
    }
    double seconds = nanos / 1_000_000_000.0;
    return (uploadedBytes / seconds) / 1_000_000_000.0;
  }
}
