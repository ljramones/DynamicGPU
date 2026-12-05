package org.dynamisengine.gpu.kernels;

import java.util.Set;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class GeneralKernelsTest {
    @Test void manifestResolvesBothBackendArtifactsForEveryGeneralOperation() {
        var library = GeneralKernels.LIBRARY;
        var expected = Set.of("cast", "ew_unary", "ew_unary_exact", "reduce_lse_exact", "ew_binary", "gather", "logic_binary",
                "logic_select", "logic_unary", "nan_check", "reduce_argmax", "reduce_lse",
                "reduce_lse_combine", "reduce_rows", "scan_rows", "scatter_add", "scatter_count", "blas_amax", "blas_axpy", "blas_axpy_inplace", "blas_combine",
                "blas_partial", "blas_scal", "from_fp8", "philox", "to_fp8");
        assertEquals(expected, library.kernels());
        for (String name : expected) {
            String expectedEntry = switch (name) {
                case "blas_amax" -> "blasAmax";
                case "blas_axpy" -> "axpy";
                case "blas_axpy_inplace" -> "axpyInPlace";
                case "blas_combine" -> "blasCombine";
                case "blas_partial" -> "blasPartial";
                case "blas_scal" -> "scal";
                case "from_fp8" -> "fromFp8";
                case "to_fp8" -> "toFp8";
                default -> name;
            };
            assertEquals(expectedEntry, library.entryPoint(name));
            assertNotNull(library.bundle(name));
        }
    }

    @Test void bf16RoundTripPreservesEveryValueAndQuietsNaNs() {
        for (int bits = 0; bits <= 0xffff; bits++) {
            float decoded = Cast.bf16ToFloat((short) bits);
            assertEquals(bits << 16, Float.floatToRawIntBits(decoded));
            int expected = Float.isNaN(decoded) ? bits | 0x40 : bits;
            assertEquals(expected, Short.toUnsignedInt(Cast.floatToBf16(decoded)));
        }
        assertEquals(0x3f80, Short.toUnsignedInt(Cast.floatToBf16(Float.intBitsToFloat(0x3f808000))));
        assertEquals(0x3f82, Short.toUnsignedInt(Cast.floatToBf16(Float.intBitsToFloat(0x3f818000))));
    }
}
