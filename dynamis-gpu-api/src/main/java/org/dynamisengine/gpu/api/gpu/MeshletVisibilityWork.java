package org.dynamisengine.gpu.api.gpu;

import org.dynamisengine.vectrix.geometry.FrustumPlanes;

import java.util.Objects;
import org.dynamisengine.gpu.api.resource.GpuMeshletBoundsResource;

/**
 * Describes one meshlet visibility compute work unit.
 */
public final class MeshletVisibilityWork {
  private final GpuMeshletBoundsResource boundsResource;
  private final int meshletCount;
  private final FrustumPlanes frustum;

  public MeshletVisibilityWork(
      GpuMeshletBoundsResource boundsResource, int meshletCount, FrustumPlanes frustum) {
    this.boundsResource = Objects.requireNonNull(boundsResource, "boundsResource");
    this.frustum = copyPlanes(Objects.requireNonNull(frustum, "frustum"));
    if (meshletCount < 0) {
      throw new IllegalArgumentException("meshletCount must be >= 0");
    }
    if (meshletCount > boundsResource.meshletCount()) {
      throw new IllegalArgumentException(
          "meshletCount exceeds bounds resource meshlet count: requested="
              + meshletCount
              + " resource="
              + boundsResource.meshletCount());
    }
    this.meshletCount = meshletCount;
  }

  public static MeshletVisibilityWork forAllMeshlets(
      GpuMeshletBoundsResource boundsResource, FrustumPlanes frustum) {
    Objects.requireNonNull(boundsResource, "boundsResource");
    return new MeshletVisibilityWork(boundsResource, boundsResource.meshletCount(), frustum);
  }

  public GpuMeshletBoundsResource boundsResource() {
    return boundsResource;
  }

  public int meshletCount() {
    return meshletCount;
  }

  public FrustumPlanes frustum() {
    return copyPlanes(frustum);
  }

  private static FrustumPlanes copyPlanes(FrustumPlanes source) {
    FrustumPlanes copy = new FrustumPlanes();
    System.arraycopy(source.x, 0, copy.x, 0, FrustumPlanes.COUNT);
    System.arraycopy(source.y, 0, copy.y, 0, FrustumPlanes.COUNT);
    System.arraycopy(source.z, 0, copy.z, 0, FrustumPlanes.COUNT);
    System.arraycopy(source.w, 0, copy.w, 0, FrustumPlanes.COUNT);
    return copy;
  }
}
