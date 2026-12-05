package org.dynamisengine.gpu.api.resource;

import java.util.List;
import java.util.Objects;
import org.dynamisengine.gpu.api.buffer.GpuBuffer;
import org.dynamisengine.gpu.api.layout.IndexType;
import org.dynamisengine.gpu.api.layout.SubmeshRange;
import org.dynamisengine.gpu.api.layout.VertexLayout;

/**
 * GPU-owned mesh buffers and draw-range metadata.
 */
public final class GpuMeshResource implements AutoCloseable {
  private final GpuBuffer vertexBuffer;
  private final GpuBuffer indexBuffer;
  private final VertexLayout vertexLayout;
  private final IndexType indexType;
  private final List<SubmeshRange> submeshes;
  private boolean vertexClosed;
  private boolean indexClosed;

  public GpuMeshResource(
      GpuBuffer vertexBuffer,
      GpuBuffer indexBuffer,
      VertexLayout vertexLayout,
      IndexType indexType,
      List<SubmeshRange> submeshes) {
    this.vertexBuffer = vertexBuffer;
    this.vertexLayout = Objects.requireNonNull(vertexLayout, "vertexLayout");
    Objects.requireNonNull(submeshes, "submeshes");
    boolean emptyIndexed = indexType != null && indexBuffer == null && submeshes.isEmpty();
    if (vertexBuffer == null && (indexBuffer != null || !submeshes.isEmpty())) {
      throw new IllegalArgumentException("draws and index buffers require a vertex buffer");
    }
    if (submeshes.isEmpty() && vertexBuffer != null && !emptyIndexed) {
      throw new IllegalArgumentException("a nonempty vertex stream needs a draw range or an empty index stream");
    }
    if (!emptyIndexed && (indexBuffer == null) != (indexType == null)) {
      throw new IllegalArgumentException("indexBuffer and indexType must both be present or both be absent");
    }
    this.indexBuffer = indexBuffer;
    this.indexType = indexType;
    this.submeshes = List.copyOf(submeshes);
  }

  /** An empty vertex stream has no native allocation. */
  public GpuBuffer vertexBuffer() {
    return vertexBuffer;
  }

  /** A mesh with zero logical indices has no native index allocation. */
  public GpuBuffer indexBuffer() {
    return indexBuffer;
  }

  public VertexLayout vertexLayout() {
    return vertexLayout;
  }

  public IndexType indexType() {
    return indexType;
  }

  public List<SubmeshRange> submeshes() {
    return submeshes;
  }

  public boolean isIndexed() {
    return indexType != null;
  }

  public synchronized boolean isClosed() {
    return vertexClosed && (indexBuffer == null || indexClosed);
  }

  @Override
  public synchronized void close() {
    RuntimeException failure = null;
    if (!vertexClosed) {
      try {
        if (vertexBuffer != null) vertexBuffer.close();
        vertexClosed = true;
      } catch (RuntimeException e) {
        failure = e;
      }
    }
    if (indexBuffer != null && !indexClosed) {
      try {
        indexBuffer.close();
        indexClosed = true;
      } catch (RuntimeException e) {
        if (failure == null) failure = e;
        else failure.addSuppressed(e);
      }
    }
    if (failure != null) throw failure;
  }
}
