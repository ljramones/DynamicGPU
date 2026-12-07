package org.dynamisengine.gpu.texture;

import static org.junit.jupiter.api.Assertions.*;
import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.test.compute.MockComputeProvider;
import org.dynamisengine.texture.image.ColorSpace;
import org.dynamisengine.texture.image.PixelFormat;
import org.dynamisengine.texture.mip.MipSettings;
import org.junit.jupiter.api.Test;

class MipCapabilityTest {
    @Test void missingInt64IsRefusedBeforeAllocating() {
        try (var device = new MockComputeProvider().adapters().getFirst().open()) {
            var error = assertThrows(ComputeException.class, () -> GpuMipGenerator.create(device,5,3,
                    PixelFormat.RGBA8_UNORM,ColorSpace.LINEAR,MipSettings.defaults()));
            assertEquals(ComputeException.Code.UNSUPPORTED,error.code());
            assertEquals("LDR mip generation requires INT64",error.getMessage());
        }
    }
}
