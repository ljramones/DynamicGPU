package org.dynamisengine.gpu.meshforge;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import org.dynamisengine.gpu.api.layout.IndexType;
import org.dynamisengine.gpu.api.layout.SubmeshRange;
import org.dynamisengine.gpu.api.layout.VertexAttribute;
import org.dynamisengine.gpu.api.layout.VertexFormat;
import org.dynamisengine.meshforge.api.Meshes;
import org.dynamisengine.meshforge.api.Packers;
import org.dynamisengine.meshforge.core.attr.AttributeKey;
import org.dynamisengine.meshforge.core.attr.AttributeSemantic;
import org.dynamisengine.meshforge.core.mesh.MeshData;
import org.dynamisengine.meshforge.core.topology.Topology;
import org.dynamisengine.meshforge.pack.buffer.PackedMeshView;
import org.dynamisengine.meshforge.pack.buffer.PackedMesh;
import org.dynamisengine.meshforge.pack.packer.MeshPacker;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PackedMeshUploadsTest {
  @Test
  void mapsMeshForgePayloadToApiUploadPlan() {
    MeshData mesh = Meshes.cube(1.0f);
    PackedMesh packed = MeshPacker.pack(mesh, Packers.realtimeFast());
    PackedMeshView payload = packed;

    var plan = PackedMeshUploads.toApiPlan(payload);

    assertNotNull(plan.vertexLayout());
    assertEquals(payload.layout().strideBytes(), plan.vertexLayout().strideBytes());
    assertEquals(payload.vertexBuffer().remaining(), plan.vertexData().remaining());
    assertEquals(payload.submeshes().size(), plan.submeshes().size());
    assertTrue(plan.submeshes().stream().allMatch(s -> s.baseVertex() == 0));

    if (payload.indexBytes() != null && payload.indexType() != null) {
      assertNotNull(plan.indexData());
      assertEquals(payload.indexBytes().remaining(), plan.indexData().remaining());
      assertNotNull(plan.indexType());
    }
  }

  @Test
  void mapsInRangeRealtimeUvsToNormalizedUnsignedShorts() {
    var mesh = Meshes.cube(1);
    var uv = mesh.addAttribute(AttributeSemantic.UV, 0, org.dynamisengine.meshforge.core.attr.VertexFormat.F32x2);
    for (int v = 0; v < mesh.vertexCount(); v++) uv.set2f(v, 0.25f, 0.75f);
    var payload = MeshPacker.pack(mesh, Packers.realtime());
    var packedUv = payload.layout().entry(new AttributeKey(AttributeSemantic.UV, 0));
    assertEquals(org.dynamisengine.meshforge.core.attr.VertexFormat.UNORM16x2, packedUv.format());
    for (var plan : List.of(PackedMeshUploads.toApiPlan(payload), PackedMeshUploads.borrowPlan(payload))) {
      var attr = plan.vertexLayout().attributes().stream().filter(a -> a.offsetBytes() == packedUv.offsetBytes())
          .findFirst().orElseThrow();
      assertEquals(VertexFormat.UNORM16X2, attr.format());
      assertEquals(16384, Short.toUnsignedInt(plan.vertexData().getShort(attr.offsetBytes())));
      assertEquals(49151, Short.toUnsignedInt(plan.vertexData().getShort(attr.offsetBytes() + 2)));
    }
  }

  @Test
  void uploadsPaddedUint16TriangleAndDrawsThreeIndices() {
    var mesh = Meshes.builder(Topology.TRIANGLES)
        .vertex(0, 0, 0).vertex(1, 0, 0).vertex(0, 1, 0).triangle(0, 1, 2).build();
    var payload = MeshPacker.pack(mesh, Packers.realtime());
    assertEquals(PackedMesh.IndexType.UINT16, payload.indexType());
    assertEquals(3, payload.indexCount());
    assertEquals(8, payload.indexBytes().remaining());
    for (var plan : List.of(PackedMeshUploads.toApiPlan(payload), PackedMeshUploads.borrowPlan(payload))) {
      assertEquals(8, plan.indexData().remaining());
      assertEquals(List.of(new SubmeshRange(0, 3, 0)), plan.submeshes());
    }
  }

  @Test
  void snapshotAndBorrowRespectBufferWindowsAndHaveDistinctLifetimes() {
    var layout = MeshPacker.pack(Meshes.cube(1), Packers.realtimeMinimal()).layout();
    int bytes = 3 * layout.strideBytes();
    var vertices = ByteBuffer.allocateDirect(bytes + 8).order(ByteOrder.LITTLE_ENDIAN);
    vertices.position(4).limit(4 + bytes).putFloat(4, 2.5f);
    var indices = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
    indices.position(4);
    indices.putInt(4, 2);
    var payload = new TestView(layout, 3, vertices.asReadOnlyBuffer(),
        PackedMesh.IndexType.UINT32, 3, indices.asReadOnlyBuffer(), List.of());
    var snapshot = PackedMeshUploads.toApiPlan(payload);
    var borrowed = PackedMeshUploads.borrowPlan(payload);

    assertEquals(4, payload.vertexBuffer().position());
    assertEquals(4, payload.indexBytes().position());
    payload.vertexBuffer().position(8);
    payload.indexBytes().limit(8);
    vertices.putFloat(4, 6.5f);
    indices.putInt(4, 1);

    assertEquals(bytes, borrowed.vertexData().remaining());
    assertEquals(12, borrowed.indexData().remaining());
    assertTrue(borrowed.vertexData().isDirect());
    assertTrue(borrowed.vertexData().isReadOnly());
    assertTrue(borrowed.indexData().isReadOnly());
    assertEquals(6.5f, borrowed.vertexData().getFloat(0));
    assertEquals(1, borrowed.indexData().getInt(0));
    assertEquals(2.5f, snapshot.vertexData().getFloat(0));
    assertEquals(2, snapshot.indexData().getInt(0));
    assertEquals(IndexType.UINT32, snapshot.indexType());
    assertEquals(List.of(new SubmeshRange(0, 3, 0)), snapshot.submeshes());
  }

  @Test
  void indexedEmptyWorkspaceProducesNoDraws() {
    var cube = Meshes.cube(1);
    var mesh = new MeshData(Topology.TRIANGLES, cube.schema(), cube.vertexCount(), new int[0], List.of());
    var workspace = new org.dynamisengine.meshforge.pack.packer.RuntimePackWorkspace();
    var view = org.dynamisengine.meshforge.pack.packer.RuntimeMeshPacker.packInto(mesh, Packers.realtime(), workspace);
    for (var input : List.of(view, view.copy())) {
      var plan = PackedMeshUploads.borrowPlan(input);
      assertEquals(IndexType.UINT16, plan.indexType());
      assertEquals(0, plan.indexData().remaining());
      assertTrue(plan.submeshes().isEmpty());
    }
  }

  @Test
  void preservesLayoutOrderAndNonemptyDrawRangesForUnindexedGeometry() {
    var packed = MeshPacker.pack(Meshes.cube(1), Packers.realtimeFast());
    var source = packed;
    var payload = new TestView(source.layout(), source.vertexCount(), source.vertexBuffer(),
        null, 0, null, List.of(new PackedMesh.SubmeshRange(0, 3, "first"),
        new PackedMesh.SubmeshRange(3, 0, null), new PackedMesh.SubmeshRange(3, 3, "second")));
    var plan = PackedMeshUploads.borrowPlan(payload);
    assertNull(plan.indexData());
    assertNull(plan.indexType());
    assertEquals(List.of(new SubmeshRange(0, 3, 0), new SubmeshRange(3, 3, 0)), plan.submeshes());
    assertEquals(new VertexAttribute(0, 0, VertexFormat.FLOAT3), plan.vertexLayout().attributes().getFirst());
  }

  @Test
  void rejectsContradictoryCountsAndOutOfBoundsDraws() {
    var source = MeshPacker.pack(Meshes.cube(1), Packers.realtimeFast());
    var layout = source.layout();
    var vertices = source.vertexBuffer();
    int count = source.vertexCount();
    for (var invalid : List.of(
        new TestView(layout, count + 1, vertices, null, 0, null, List.of()),
        new TestView(layout, count, vertices, null, 3, null, List.of()),
        new TestView(layout, count, vertices, PackedMesh.IndexType.UINT16, 3, null, List.of()),
        new TestView(layout, count, vertices, PackedMesh.IndexType.UINT16, 3, ByteBuffer.allocate(7), List.of()),
        new TestView(layout, count, vertices, PackedMesh.IndexType.UINT16, 3, ByteBuffer.allocate(10), List.of()),
        new TestView(layout, count, vertices, PackedMesh.IndexType.UINT16, 3, ByteBuffer.allocate(8),
            List.of(new PackedMesh.SubmeshRange(0, 4, null))),
        new TestView(layout, count, vertices, PackedMesh.IndexType.UINT32, 3, ByteBuffer.allocate(8), List.of()),
        new TestView(layout, count, vertices, null, 0, null,
            List.of(new PackedMesh.SubmeshRange(count, Integer.MAX_VALUE, null))))) {
      assertThrows(IllegalArgumentException.class, () -> PackedMeshUploads.borrowPlan(invalid));
    }
  }
  /** Custom view used to test sliced buffers and inconsistent third-party metadata. */
  private record TestView(org.dynamisengine.meshforge.pack.layout.VertexLayout layout, int vertexCount,
                          ByteBuffer vertexBuffer, PackedMesh.IndexType indexType, int indexCount,
                          ByteBuffer indexBytes, List<PackedMesh.SubmeshRange> submeshes) implements PackedMeshView {
    public org.dynamisengine.meshforge.pack.buffer.MeshletBufferView meshletsOrNull() { return null; }
    public ByteBuffer meshletDescriptorBufferOrNull() { return null; }
    public int meshletDescriptorStrideBytes() { return 0; }
  }
}
