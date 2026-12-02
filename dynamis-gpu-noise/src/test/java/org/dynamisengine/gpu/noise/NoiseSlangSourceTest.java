package org.dynamisengine.gpu.noise;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.cognitivedynamics.noisegen.shaders.NoiseShaders;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

/**
 * The module's copy of the Slang port is the library's, byte for byte, so the kernels run the code the library
 * documents and tests. After updating fastnoiselitenouveau: copy NoiseShaders.slangSource() over
 * src/main/slang/fastnoiselite.slang, run scripts/build-slang-kernels.sh and commit the kernels.
 * (ShaderBuildTest in dynamis-gpu-shaders checks that the committed kernels were built from the current sources.)
 */
class NoiseSlangSourceTest {
    static final Path COPY = Path.of("src/main/slang").resolve(NoiseShaders.MODULE_FILE_NAME);

    @Test void theCopyIsTheLibrarysSource() throws Exception {
        String library = NoiseShaders.slangSource();
        String copy = Files.readString(COPY);
        int line = 1, i = 0;
        while (i < Math.min(library.length(), copy.length()) && library.charAt(i) == copy.charAt(i)) { if (copy.charAt(i) == '\n') line++; i++; }
        assertEquals(library.length(), copy.length(), COPY + " differs from NoiseShaders.slangSource() from line " + line);
        assertTrue(library.equals(copy), COPY + " differs from NoiseShaders.slangSource() at line " + line);
    }

    @Test void theKernelsIncludeTheCopy() throws Exception {
        assertTrue(Files.readString(Path.of("src/main/slang/noise_common.slang")).contains("#include \"" + NoiseShaders.MODULE_FILE_NAME + "\""));
        assertEquals(NoiseShaders.SETTINGS_WORDS, 16);
    }
}
