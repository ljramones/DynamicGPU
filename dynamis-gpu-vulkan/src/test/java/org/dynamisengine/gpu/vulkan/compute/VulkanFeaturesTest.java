package org.dynamisengine.gpu.vulkan.compute;

import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.junit.jupiter.api.Test;
import java.io.IOException;
import java.util.Set;
import static org.junit.jupiter.api.Assertions.*;

/** Feature reporting and SPIR-V capability checks, without a device. */
class VulkanFeaturesTest {
    private static final int ALL_SUBGROUP_OPS = 0x1F;
    private static final VulkanFeatures NONE = new VulkanFeatures(false, false, false, false, false, false, false, false, false, 0, 0, 0, true, false, false, false, false, false);
    private static final VulkanFeatures FULL = new VulkanFeatures(true, true, true, true, true, true, true, true, true, ALL_SUBGROUP_OPS, 4, 64, true, true, false, false, true, false);

    private static byte[] tier(String name) throws IOException {
        try (var in = VulkanFeaturesTest.class.getResourceAsStream("/compute/tiers/" + name + ".spv")) { return in.readAllBytes(); }
    }

    @Test void reportsOnlyWhatIsSupported() {
        assertEquals(Set.of("FP32", "INT32", "BOOL"), NONE.dataTypes());
        assertEquals(Set.of(), NONE.shaderFeatures());
        assertEquals(Set.of("FP32", "INT32", "BOOL", "FP16", "INT16", "INT8", "INT64", "FP64"), FULL.dataTypes());
        assertTrue(FULL.shaderFeatures().containsAll(Set.of(GpuCapabilities.SUBGROUP_SHUFFLE, GpuCapabilities.ATOMIC_INT64, GpuCapabilities.ATOMIC_FLOAT32_ADD)));
        var halfOnly = new VulkanFeatures(false, false, false, false, true, false, false, false, false, 0, 0, 0, true, false, false, false, false, false);
        assertFalse(halfOnly.dataTypes().contains(GpuCapabilities.FP16), "FP16 needs 16-bit storage too");
    }

    @Test void readsDeclaredCapabilities() throws IOException {
        assertTrue(VulkanFeatures.declaredCapabilities(tier("fp16_arith")).containsAll(Set.of(1, 9, 4434)), "Shader, Float16, 16-bit access");
        assertTrue(VulkanFeatures.declaredCapabilities(tier("atomic_int64")).containsAll(Set.of(11, 12)));
    }

    @Test void preservationIsCheckedForTheRequestedWidth() {
        var bytes = java.nio.ByteBuffer.allocate(11 * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        bytes.asIntBuffer().put(new int[] {0x07230203, 0x00010300, 0, 2, 0, (2 << 16) | 17, 4466,
                (4 << 16) | 16, 1, 4461, 32});
        assertTrue(FULL.shaderFeatures().contains(GpuCapabilities.SIGNED_ZERO_INF_NAN_PRESERVE_FP32));
        FULL.checkModule(bytes.array(), "strict");
        assertEquals(ComputeException.Code.UNSUPPORTED, assertThrows(ComputeException.class,
                () -> NONE.checkModule(bytes.array(), "strict")).code());
        bytes.putInt(10 * 4, 16);
        assertThrows(ComputeException.class, () -> FULL.checkModule(bytes.array(), "strict"));
    }

    @Test void requiresFloat32EvenWhenTheModuleHasNoFloatControls() {
        var header = java.nio.ByteBuffer.allocate(20).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        header.putInt(0x07230203);
        var error = assertThrows(ComputeException.class, () -> NONE.checkModule(header.array(), "external"));
        assertEquals(ComputeException.Code.UNSUPPORTED, error.code());
        assertTrue(error.getMessage().contains("shaderSignedZeroInfNanPreserveFloat32"));
        assertTrue(error.getMessage().contains("external"));
    }

    @Test void refusesModulesNeedingDisabledFeatures() throws IOException {
        var fp32Only = new VulkanFeatures(false, false, false, false, false, false, false, false, false,
                0, 0, 0, true, false, false, false, true, false);
        for (String k : new String[] {"fp16_arith", "int8_arith", "int16_arith", "int64_arith", "fp64_arith", "subgroup_arithmetic",
                "subgroup_ballot", "subgroup_shuffle", "subgroup_vote", "atomic_float_add", "atomic_int64"}) {
            byte[] spv = tier(k);
            assertEquals(ComputeException.Code.UNSUPPORTED, assertThrows(ComputeException.class, () -> fp32Only.checkModule(spv, k)).code(), k);
            FULL.checkModule(spv, k);
        }
    }
}
