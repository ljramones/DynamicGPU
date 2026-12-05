package org.dynamisengine.gpu.kernels;

import java.util.List;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.kit.KitOptions;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract.*;

/** General FP32 arithmetic over strided and broadcast views. */
public final class Elementwise extends StridedElementwise<Elementwise.Unary, Elementwise.Binary> {
    public enum Unary {
        COPY, NEG, ABS, SQUARE, SQRT, EXP, LOG, RECIPROCAL, TANH;

        public boolean exact() { return ordinal() <= SQUARE.ordinal(); }
    }

    public enum Binary {
        ADD, SUB, MUL, DIV, MAX, MIN;

        public boolean exact() { return this != DIV; }
    }

    private Elementwise(GpuDevice device, boolean reproducible) {
        super(device, GeneralKernels.LIBRARY, reproducible ? "ew_unary_exact" : "ew_unary", "ew_binary",
                Unary.class, Binary.class, reproducible ? GeneralKernels.exactFeatures(device) : Set.of());
    }

    public static Elementwise create(GpuDevice device) { return new Elementwise(device, KitOptions.current().reproducible()); }

    /** The CPU result: bit for bit the GPU's for {@link Unary#exact()} operations; Java's {@code Math} otherwise. */
    public static float apply(Unary op, float x) {
        return switch (op) {
            case COPY -> x;
            case NEG -> Float.intBitsToFloat(Float.floatToRawIntBits(x) ^ 0x80000000);
            case ABS -> Float.intBitsToFloat(Float.floatToRawIntBits(x) & 0x7FFFFFFF);
            case SQUARE -> x * x;
            case SQRT -> (float) Math.sqrt(x);
            case EXP -> (float) Math.exp(x);
            case LOG -> (float) Math.log(x);
            case RECIPROCAL -> 1f / x;
            case TANH -> (float) Math.tanh(x);
        };
    }

    /** The CPU result: bit for bit the GPU's for {@link Binary#exact()} operations; the correctly rounded quotient for DIV. */
    public static float apply(Binary op, float a, float b) {
        return switch (op) {
            case ADD -> a + b;
            case SUB -> a - b;
            case MUL -> a * b;
            case DIV -> a / b;
            case MAX -> Math.max(a, b);
            case MIN -> Math.min(a, b);
        };
    }

    /** The accuracy contract of {@code op}. */
    public static AccuracyContract contract(Unary op) {
        String name = "Elementwise " + op;
        if (KitOptions.current().reproducible() && (op == Unary.EXP || op == Unary.LOG || op == Unary.TANH)) {
            return new AccuracyContract(name, List.of("FP32"), "none", "FP32", Order.FIXED, Bound.exact(),
                    "ReproducibleMath." + op.name().toLowerCase(java.util.Locale.ROOT));
        }
        if (op.exact()) {
            return new AccuracyContract(name, List.of("FP32"), "none", "FP32", Order.FIXED, Bound.exact(), "Elementwise.apply");
        }
        Bound bound = switch (op) {
            case SQRT -> Bound.ulps(5, "Vulkan: 1 / inversesqrt (2 ULP) through a 2.5 ULP division; Metal: correctly rounded");
            case EXP -> Bound.formula("max(4, 3 + 2|x|) ULP: Vulkan 3 + 2|x| ULP, Metal (precise) 4 ULP");
            case LOG -> Bound.formula("4 ULP for x outside [0.5, 2]; inside, absolute 2^-21 or 4 ULP, whichever is larger");
            case TANH -> Bound.formula("(8 + 4|x|) ULP: below |x| = 0.625 the polynomial's rounding (a few ULP); above, exp(2|x|)'s "
                    + "(3 + 4|x|) through the division and a subtraction that amplifies it at most 0.8 times");
            default -> Bound.ulps(2.5, "Vulkan: 1 / x within 2.5 ULP for |x| in [2^-126, 2^126]");
        };
        return new AccuracyContract(name, List.of("FP32"), "none", "FP32", Order.DEVICE, bound, "");
    }

    /** The accuracy contract of {@code op}. */
    public static AccuracyContract contract(Binary op) {
        String name = "Elementwise " + op;
        if (op.exact()) {
            return new AccuracyContract(name, List.of("FP32", "FP32"), "none", "FP32, correctly rounded", Order.FIXED,
                    Bound.exact(), "Elementwise.apply");
        }
        return new AccuracyContract(name, List.of("FP32", "FP32"), "none", "FP32", Order.DEVICE,
                Bound.ulps(2.5, "Vulkan: a / b within 2.5 ULP for |b| in [2^-126, 2^126]"), "");
    }

}
