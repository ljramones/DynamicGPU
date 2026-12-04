package org.dynamisengine.gpu.meshforge;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import org.dynamisengine.gpu.api.layout.IndexType;
import org.dynamisengine.gpu.api.layout.SubmeshRange;
import org.dynamisengine.gpu.api.layout.VertexAttribute;
import org.dynamisengine.gpu.api.layout.VertexFormat;
import org.dynamisengine.gpu.api.layout.VertexLayout;
import org.dynamisengine.gpu.api.upload.GpuGeometryUploadPlan;
import org.dynamisengine.meshforge.runtime.RuntimeGeometryPayload;
import org.dynamisengine.meshforge.pack.buffer.PackedMesh;

/**
 * Converts MeshForge runtime payloads into DynamisGPU upload plans with shader locations in MeshForge layout order.
 */
public final class MeshForgeRuntimePlanAdapter {
  private MeshForgeRuntimePlanAdapter() {}

  /** Copies the remaining bytes so the caller can immediately reuse the source workspace. */
  public static GpuGeometryUploadPlan toApiPlan(RuntimeGeometryPayload payload) {
    return plan(payload, true);
  }

  /**
   * Borrows the remaining vertex and index bytes without copying them. Keep their contents stable
   * until the consuming upload completes, including any time spent waiting in an upload queue.
   * Changing a source buffer's position or limit after this call does not affect the plan.
   */
  public static GpuGeometryUploadPlan borrowPlan(RuntimeGeometryPayload payload) {
    return plan(payload, false);
  }

  private static GpuGeometryUploadPlan plan(RuntimeGeometryPayload payload, boolean snapshot) {
    Objects.requireNonNull(payload, "payload");
    VertexLayout vertexLayout = mapLayout(payload.layout());
    if ((long) payload.vertexCount() * vertexLayout.strideBytes() != payload.vertexBytes().remaining()) {
      throw new IllegalArgumentException("vertexCount and stride must match the packed vertex bytes");
    }
    IndexType indexType = payload.indexType() == null ? null : mapIndexType(payload.indexType());
    ByteBuffer indices = payload.indexBytes();
    long indexBytes = indexType == null ? 0 : (long) payload.indexCount() * indexType.byteSize();
    long alignedBytes = (indexBytes + 3L) & ~3L;
    if ((indexType == null) != (indices == null)
        || (indexType == null && payload.indexCount() != 0)
        || (indices != null && indices.remaining() != indexBytes && indices.remaining() != alignedBytes)) {
      throw new IllegalArgumentException("index type, count and packed bytes must agree");
    }

    int drawCount = indexType == null ? payload.vertexCount() : payload.indexCount();
    List<SubmeshRange> submeshes = new ArrayList<>(payload.submeshes().size());
    if (payload.submeshes().isEmpty()) {
      submeshes.add(new SubmeshRange(0, drawCount, 0));
    }
    for (PackedMesh.SubmeshRange range : payload.submeshes()) {
      if (range.firstIndex() < 0 || range.indexCount() < 0
          || (long) range.firstIndex() + range.indexCount() > drawCount) {
        throw new IllegalArgumentException("submesh exceeds available draw elements: " + range);
      }
      if (range.indexCount() > 0) {
        submeshes.add(new SubmeshRange(range.firstIndex(), range.indexCount(), 0));
      }
    }
    return new GpuGeometryUploadPlan(bytes(payload.vertexBytes(), snapshot),
        indices == null ? null : bytes(indices, snapshot), vertexLayout, indexType, submeshes);
  }

  private static VertexLayout mapLayout(org.dynamisengine.meshforge.pack.layout.VertexLayout source) {
    Objects.requireNonNull(source, "source");
    List<VertexAttribute> attributes = new ArrayList<>(source.entries().size());
    int location = 0;
    for (var entry : source.entries().values()) {
      attributes.add(new VertexAttribute(location++, entry.offsetBytes(), mapVertexFormat(entry.format())));
    }
    return new VertexLayout(source.strideBytes(), attributes);
  }

  private static VertexFormat mapVertexFormat(org.dynamisengine.meshforge.core.attr.VertexFormat source) {
    return switch (source) {
      case F32x1 -> VertexFormat.FLOAT1;
      case F32x2 -> VertexFormat.FLOAT2;
      case F32x3 -> VertexFormat.FLOAT3;
      case F32x4 -> VertexFormat.FLOAT4;
      case I32x1 -> VertexFormat.INT32X1;
      case I32x2 -> VertexFormat.INT32X2;
      case I32x3 -> VertexFormat.INT32X3;
      case I32x4 -> VertexFormat.INT32X4;
      case UNORM16x2 -> VertexFormat.UNORM16X2;
      case F16x2 -> VertexFormat.FLOAT16X2;
      case I16x2 -> VertexFormat.INT16X2;
      case I16x4 -> VertexFormat.INT16X4;
      case U16x4 -> VertexFormat.UINT16X4;
      case SNORM16x4 -> VertexFormat.SNORM16X4;
      case I8x4 -> VertexFormat.INT8X4;
      case U8x4 -> VertexFormat.UINT8X4;
      case UNORM8x4 -> VertexFormat.UNORM8X4;
      case SNORM8x4 -> VertexFormat.SNORM8X4;
      case OCTA_SNORM16x2 -> VertexFormat.OCTA_SNORM16X2;
    };
  }

  private static IndexType mapIndexType(PackedMesh.IndexType source) {
    return switch (source) {
      case UINT16 -> IndexType.UINT16;
      case UINT32 -> IndexType.UINT32;
    };
  }

  private static ByteBuffer bytes(ByteBuffer source, boolean snapshot) {
    ByteBuffer data = source.slice();
    if (snapshot) {
      data = ByteBuffer.allocate(data.remaining()).put(data).flip();
    }
    return data.order(ByteOrder.LITTLE_ENDIAN);
  }
}
