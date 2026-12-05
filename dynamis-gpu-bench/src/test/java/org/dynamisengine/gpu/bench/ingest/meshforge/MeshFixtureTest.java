package org.dynamisengine.gpu.bench.ingest.meshforge;

import static org.junit.jupiter.api.Assertions.*;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class MeshFixtureTest {
    @Test
    void cookerOutputAndDirectPackingYieldTheSameUploadBytes(@TempDir Path directory) throws Exception {
        var source = copy("triangle.obj", directory);
        assertEquals(source, MeshFixture.preferredInput(source));
        var raw = MeshFixture.load(source);
        var cooked = copy("triangle.mgi", directory);
        assertEquals(cooked, MeshFixture.preferredInput(source));
        var decoded = MeshFixture.load(cooked);
        assertEquals(raw.layout().entries(), decoded.layout().entries());
        assertEquals(raw.vertexBuffer(), decoded.vertexBuffer());
        assertEquals(raw.indexBytes(), decoded.indexBytes());
        assertEquals(raw.submeshes(), decoded.submeshes());
        assertEquals(3, decoded.indexCount());
    }

    private Path copy(String name, Path directory) throws Exception {
        Path file = directory.resolve(name);
        try (var bytes = getClass().getResourceAsStream("/mesh-ingest/" + name)) {
            assertNotNull(bytes);
            Files.copy(bytes, file);
        }
        return file;
    }
}
