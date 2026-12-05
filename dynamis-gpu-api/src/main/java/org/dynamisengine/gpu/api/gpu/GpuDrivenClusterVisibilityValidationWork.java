package org.dynamisengine.gpu.api.gpu;

import org.dynamisengine.vectrix.geometry.FrustumPlanes;

import java.util.Objects;
import org.dynamisengine.gpu.api.resource.GpuMeshletBoundsResource;
import org.dynamisengine.gpu.api.resource.GpuMeshletDrawMetadataPayload;

/**
 * End-to-end validation work input for the GPU-driven cluster visibility chain.
 */
public final class GpuDrivenClusterVisibilityValidationWork {
  private final MeshletVisibilityWork visibilityWork;
  private final GpuMeshletDrawMetadataPayload drawMetadata;

  public GpuDrivenClusterVisibilityValidationWork(
      GpuMeshletBoundsResource boundsResource,
      FrustumPlanes frustum,
      GpuMeshletDrawMetadataPayload drawMetadata,
      int meshletCount) {
    this.visibilityWork = new MeshletVisibilityWork(boundsResource, meshletCount, frustum);
    this.drawMetadata = Objects.requireNonNull(drawMetadata, "drawMetadata");
    if (drawMetadata.meshletCount() < meshletCount) {
      throw new IllegalArgumentException(
          "draw metadata meshlet count is smaller than meshletCount: metadata="
              + drawMetadata.meshletCount()
              + " meshletCount="
              + meshletCount);
    }
  }

  public static GpuDrivenClusterVisibilityValidationWork forAllMeshlets(
      GpuMeshletBoundsResource boundsResource,
      FrustumPlanes frustum,
      GpuMeshletDrawMetadataPayload drawMetadata) {
    Objects.requireNonNull(boundsResource, "boundsResource");
    return new GpuDrivenClusterVisibilityValidationWork(
        boundsResource, frustum, drawMetadata, boundsResource.meshletCount());
  }

  public GpuMeshletBoundsResource boundsResource() {
    return visibilityWork.boundsResource();
  }

  public FrustumPlanes frustum() {
    return visibilityWork.frustum();
  }

  MeshletVisibilityWork visibilityWork() {
    return visibilityWork;
  }

  public GpuMeshletDrawMetadataPayload drawMetadata() {
    return drawMetadata;
  }

  public int meshletCount() {
    return visibilityWork.meshletCount();
  }
}

