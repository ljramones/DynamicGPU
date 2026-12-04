package org.dynamisengine.gpu.api.compute.kit;

import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.api.compute.Dimensions;

/** A kernel author's host-side contract for changes to an already recorded dispatch. */
public final class ReplayBounds {
    private static final VarHandle WORD = MethodHandles.byteArrayViewVarHandle(int[].class, ByteOrder.LITTLE_ENDIAN);

    /** The region's storage identifier is opaque and local to its device. */
    public record Region(long storage, long offset, long bytes) {}

    /** Immutable inputs to a bounds check. A validator cannot modify data that will reach the driver. */
    public static final class Arguments {
        private final byte[] parameters;
        private final Dimensions groups;
        private final boolean indirect;
        private final Map<Integer, Region> bindings;

        public Arguments(byte[] parameters, Dimensions groups, Map<Integer, Region> bindings) {
            this(parameters, groups, bindings, false);
        }

        public Arguments(byte[] parameters, Dimensions groups, Map<Integer, Region> bindings, boolean indirect) {
            this.indirect = indirect;
            this.parameters = parameters.clone();
            this.groups = Objects.requireNonNull(groups);
            this.bindings = Map.copyOf(bindings);
        }

        public int word(int byteOffset) {
            return (int) WORD.get(parameters, byteOffset);
        }

        public long u32(int byteOffset) { return Integer.toUnsignedLong(word(byteOffset)); }
        public Dimensions groups() { return groups; }

        public Region binding(int slot) {
            Region region = bindings.get(slot);
            if (region == null) throw new IllegalArgumentException("No buffer at slot " + slot);
            return region;
        }
    }

    @FunctionalInterface
    public interface Validator {
        /** Check the final edited dispatch relative to its trusted, originally recorded bounds. */
        void validate(Arguments recorded, Arguments edited);
    }

    private static final ReplayBounds OPAQUE = new ReplayBounds(null, null);
    private final Set<Integer> shapeOffsets;
    private final Validator validator;

    private ReplayBounds(Set<Integer> shapeOffsets, Validator validator) {
        this.shapeOffsets = shapeOffsets == null ? null : Set.copyOf(shapeOffsets);
        this.validator = validator;
    }

    /** For kernels without declarations, every parameter word can affect shape. */
    public static ReplayBounds opaque() { return OPAQUE; }

    /** Declare the shape-changing fields of a raw 32-bit ABI by byte offset. */
    public static ReplayBounds of(Set<Integer> shapeOffsets, Validator validator) {
        for (int offset : shapeOffsets) {
            if (offset < 0 || offset % 4 != 0) throw new IllegalArgumentException("Invalid shape field offset " + offset);
        }
        return new ReplayBounds(shapeOffsets, validator);
    }

    public void checkLayout(int parameterBytes) {
        if (shapeOffsets != null && shapeOffsets.stream().anyMatch(offset -> offset >= parameterBytes))
            throw new IllegalArgumentException("Replay declaration exceeds the parameter block");
    }

    public static void require(boolean condition, String reason) {
        if (!condition) throw new ComputeException(ComputeException.Code.INVALID_ARGUMENT, reason);
    }

    public void check(String kernel, Arguments recorded, Arguments edited) {
        boolean shapeChanged = shapeOffsets == null ? !Arrays.equals(recorded.parameters, edited.parameters)
                : shapeOffsets.stream().anyMatch(at -> recorded.word(at) != edited.word(at));
        if (!shapeChanged && recorded.groups.equals(edited.groups) && recorded.bindings.equals(edited.bindings)) return;
        require(!edited.indirect, kernel + " replay bounds cannot be checked for GPU-supplied indirect groups");
        require(validator != null, kernel + " needs a replay bounds validator for the changed shape, grid or bindings");
        try {
            validator.validate(recorded, edited);
        } catch (IllegalArgumentException | ArithmeticException e) {
            throw new ComputeException(ComputeException.Code.INVALID_ARGUMENT, kernel + " replay: " + e.getMessage(), e);
        }
    }
}
