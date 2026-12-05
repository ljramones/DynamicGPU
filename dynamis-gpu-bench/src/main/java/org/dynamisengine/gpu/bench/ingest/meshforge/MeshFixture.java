package org.dynamisengine.gpu.bench.ingest.meshforge;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import org.dynamisengine.meshforge.api.Packers;
import org.dynamisengine.meshforge.api.Pipelines;
import org.dynamisengine.meshforge.loader.MeshLoaders;
import org.dynamisengine.meshforge.mgi.MgiPackedMeshCodec;
import org.dynamisengine.meshforge.pack.buffer.PackedMesh;
import org.dynamisengine.meshforge.pack.packer.MeshPacker;

/** Benchmark inputs. Cooked fixtures are produced separately by the AssetPipeline CLI. */
final class MeshFixture {
  private static final MeshLoaders LOADERS = MeshLoaders.defaults();
  private MeshFixture() {}

  static Path cookedName(Path source) {
    String name = source.getFileName().toString();
    int extension = name.lastIndexOf('.');
    return Path.of((extension < 0 ? name : name.substring(0, extension)) + ".mgi");
  }

  static Path preferredInput(Path source) {
    Path cooked = source.resolveSibling(cookedName(source));
    return Files.isRegularFile(cooked) ? cooked : source;
  }

  static boolean isCooked(Path input) {
    return input.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".mgi");
  }

  static PackedMesh load(Path input) throws IOException {
    if (isCooked(input)) {
      return MgiPackedMeshCodec.read(Files.readAllBytes(input)).mesh();
    }
    return MeshPacker.pack(Pipelines.realtimeFast(LOADERS.load(input)), Packers.realtimeFast());
  }
}
