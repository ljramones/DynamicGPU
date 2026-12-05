package org.dynamisengine.gpu.api.upload;

import java.nio.ByteBuffer;
import java.util.List;
import java.util.Objects;
import org.dynamisengine.gpu.api.layout.IndexType;
import org.dynamisengine.gpu.api.layout.SubmeshRange;
import org.dynamisengine.gpu.api.layout.VertexLayout;

/**
 * Opaque packed geometry payload plus explicit layout metadata.
 *
 * @param vertexData packed vertex bytes
 * @param indexData optional packed index bytes, empty for an indexed mesh with zero draw ranges
 * @param vertexLayout vertex attribute layout metadata
 * @param indexType optional index element type; required when indexData is present
 * @param submeshes draw ranges encoded against the packed geometry buffers
 */
public record GpuGeometryUploadPlan(
    ByteBuffer vertexData,
    ByteBuffer indexData,
    VertexLayout vertexLayout,
    IndexType indexType,
    List<SubmeshRange> submeshes) {

  public GpuGeometryUploadPlan {
    Objects.requireNonNull(vertexData, "vertexData");
    Objects.requireNonNull(vertexLayout, "vertexLayout");
    Objects.requireNonNull(submeshes, "submeshes");
    boolean hasVertices = vertexData.hasRemaining();
    boolean hasDrawElements = indexData == null ? hasVertices : indexData.hasRemaining();
    if ((!hasVertices && hasDrawElements) || submeshes.isEmpty() == hasDrawElements) {
      throw new IllegalArgumentException("draw ranges require vertices and a nonempty draw stream");
    }
    if ((indexData == null) != (indexType == null)) {
      throw new IllegalArgumentException("indexData and indexType must both be present or both be absent");
    }

    vertexData = vertexData.asReadOnlyBuffer().order(vertexData.order());
    if (indexData != null) {
      indexData = indexData.asReadOnlyBuffer().order(indexData.order());
    }
    submeshes = List.copyOf(submeshes);
  }
}
