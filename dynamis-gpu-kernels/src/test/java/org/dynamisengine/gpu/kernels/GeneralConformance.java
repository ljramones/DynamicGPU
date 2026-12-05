package org.dynamisengine.gpu.kernels;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.EnumSet;
import java.util.SplittableRandom;
import org.dynamisengine.gpu.api.compute.BufferDescriptor;
import org.dynamisengine.gpu.api.compute.BufferUsage;
import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.api.compute.GpuReadback;
import org.dynamisengine.gpu.api.compute.KernelErrors;
import org.dynamisengine.gpu.api.compute.Placement;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract;
import org.dynamisengine.gpu.api.compute.kit.StridedView;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/**
 * The kit primitives on a real device: exact operations bit for bit against their CPU references, the others within
 * their accuracy contracts, over dense, strided, transposed, broadcast and batched views.
 */
abstract class GeneralConformance {
    protected abstract GpuProvider provider();
    protected GpuDevice device;
    static final Duration WAIT = Duration.ofSeconds(60);

    @BeforeEach void open() { device = provider().adapters().getFirst().open(); }
    @AfterEach void close() { device.close(); }

    GpuBuffer buffer(long bytes) {
        return device.allocate(new BufferDescriptor(Math.max(4, bytes), EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE,
                BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
    }

    static byte[] bytes(float[] f) {
        var b = ByteBuffer.allocate(4 * f.length).order(ByteOrder.nativeOrder());
        for (float v : f) b.putFloat(v);
        return b.array();
    }

    static float[] floats(GpuReadback r) {
        var b = ByteBuffer.wrap(r.bytes()).order(ByteOrder.nativeOrder());
        float[] f = new float[r.bytes().length / 4];
        for (int i = 0; i < f.length; i++) f[i] = b.getFloat(4 * i);
        return f;
    }

    static int[] ints(GpuReadback r) {
        var b = ByteBuffer.wrap(r.bytes()).order(ByteOrder.nativeOrder());
        int[] f = new int[r.bytes().length / 4];
        for (int i = 0; i < f.length; i++) f[i] = b.getInt(4 * i);
        return f;
    }

    /** Random normal floats in [-range, range], with special values sprinkled in when {@code specials}. */
    static float[] random(int n, long seed, double range, boolean specials) {
        var r = new SplittableRandom(seed);
        float[] special = {0f, -0f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 1f, -1f, Float.MAX_VALUE};
        float[] f = new float[n];
        for (int i = 0; i < n; i++) {
            f[i] = specials && r.nextInt(16) == 0 ? special[r.nextInt(special.length)] : (float) ((r.nextDouble() * 2 - 1) * range);
        }
        return f;
    }

    static void assertSameBits(float want, float got, String where) {
        if (Float.isNaN(want) && Float.isNaN(got)) return;
        assertEquals(Float.floatToRawIntBits(want), Float.floatToRawIntBits(got), where + ": want " + want + ", got " + got);
    }

    /** Runs a unary op from x (whole buffer) into y (whole buffer) and returns y. */
    float[] unary(Elementwise ew, Elementwise.Unary op, float[] x, StridedView xv, int yLength, StridedView yv) {
        try (var gx = buffer(4L * x.length); var gy = buffer(4L * yLength); var e = device.encoder()) {
            float[] init = new float[yLength];
            java.util.Arrays.fill(init, -7f);
            e.upload(gx, bytes(x)).upload(gy, bytes(init));
            ew.unary(e, op, gx, xv, gy, yv);
            var r = e.download(gy);
            try (var s = device.queue().submit(e)) { assertTrue(s.await(WAIT)); }
            return floats(r);
        }
    }

    @Test void unaryOperationsMeetTheirContracts() {
        int rows = 37, cols = 53, ld = 64;
        float[] x = random(rows * ld, 1, 50, true);
        var xv = StridedView.matrix(0, rows, cols, ld);
        var yv = StridedView.matrix(rows, cols);   // dense output
        try (var ew = Elementwise.create(device)) {
            for (var op : Elementwise.Unary.values()) {
                float[] in = x.clone();
                if (op == Elementwise.Unary.EXP) for (int i = 0; i < in.length; i++) in[i] = Float.isFinite(in[i]) ? in[i] / 8 : in[i];   // stay in range
                float[] y = unary(ew, op, in, xv, rows * cols, yv);
                var contract = Elementwise.contract(op);
                assertEquals(op.exact(), contract.reproducible(), op.toString());
                long worst = 0;
                for (int i = 0; i < rows; i++) {
                    for (int j = 0; j < cols; j++) {
                        float a = in[i * ld + j], got = y[i * cols + j];
                        String where = op + " of " + a + " at (" + i + ", " + j + ")";
                        if (op.exact()) { assertSameBits(Elementwise.apply(op, a), got, where); continue; }
                        double exact = switch (op) {
                            case SQRT -> Math.sqrt(a);
                            case EXP -> Math.exp(a);
                            case LOG -> Math.log(a);



                            case TANH -> Math.tanh(a);
                            default -> 1.0 / a;
                        };
                        float want = (float) exact;
                        if (Float.isNaN(want) || Float.isInfinite(want) || want == 0 || Math.abs(want) < 0x1p-126) {
                            // special cases: NaN stays NaN, overflow to infinity, exact zero; subnormals may flush
                            if (Float.isNaN(want)) assertTrue(Float.isNaN(got), where);
                            else if (Math.abs(want) >= 0x1p-126 || want == 0) assertSameBits(want, got, where);
                            continue;
                        }
                        long ulps = AccuracyContract.ulpDistance(want, got);
                        worst = Math.max(worst, ulps);
                        double allowed = switch (op) {
                            case EXP -> Math.max(4, 3 + 2 * Math.abs(a));
                            case LOG -> (a < 0.5 || a > 2) ? 4 : Math.max(4, 0x1p-21 / Math.ulp(want));


                            case TANH -> 8 + 4 * Math.abs(a);
                            default -> contract.bound().ulps();
                        };
                        assertTrue(ulps <= allowed, where + ": " + ulps + " ULP, contract " + contract.bound().formula());
                    }
                }
                if (!op.exact()) System.out.println("elementwise " + op + " on " + device.adapter().name() + ": worst " + worst + " ULP");
            }
        }
    }

    @Test void binaryOperationsBroadcastAndMeetTheirContracts() {
        int rows = 29, cols = 70;
        float[] a = random(cols * rows, 2, 100, true), b = random(cols, 3, 100, true);
        // a is stored transposed (cols x rows) and read through a transposed view; b is a row broadcast down the rows
        var av = StridedView.matrix(cols, rows).transpose(0, 1);
        var bv = StridedView.contiguous(cols);
        var yv = StridedView.matrix(rows, cols);
        try (var ew = Elementwise.create(device)) {
            for (var op : Elementwise.Binary.values()) {
                float[] y;
                try (var ga = buffer(4L * a.length); var gb = buffer(4L * b.length); var gy = buffer(4L * rows * cols); var e = device.encoder()) {
                    e.upload(ga, bytes(a)).upload(gb, bytes(b));
                    ew.binary(e, op, ga, av, gb, bv, gy, yv);
                    var r = e.download(gy);
                    try (var s = device.queue().submit(e)) { assertTrue(s.await(WAIT)); }
                    y = floats(r);
                }
                long worst = 0;
                for (int i = 0; i < rows; i++) {
                    for (int j = 0; j < cols; j++) {
                        float x1 = a[j * rows + i], x2 = b[j], got = y[i * cols + j];
                        float want = Elementwise.apply(op, x1, x2);
                        String where = op + "(" + x1 + ", " + x2 + ") at (" + i + ", " + j + ")";
                        if (Math.abs(want) < 0x1p-126 && want != 0) continue;   // subnormal results may flush
                        if (op.exact() || !Float.isFinite(want) || want == 0) { assertSameBits(want, got, where); continue; }
                        if (Math.abs(x2) < 0x1p-126 || Math.abs(x2) > 0x1p126) continue;
                        long ulps = AccuracyContract.ulpDistance(want, got);
                        worst = Math.max(worst, ulps);
                        assertTrue(ulps <= 2.5, where + ": " + ulps + " ULP");
                    }
                }
                if (!op.exact()) System.out.println("elementwise " + op + " on " + device.adapter().name() + ": worst " + worst + " ULP");
            }
            // shapes that do not broadcast, and outputs that alias themselves, are refused
            try (var g = buffer(4L * rows * cols); var e = device.encoder()) {
                assertThrows(IllegalArgumentException.class, () -> ew.binary(e, Elementwise.Binary.ADD, g, StridedView.contiguous(3), g,
                        StridedView.contiguous(1), g, StridedView.contiguous(5)));
                assertThrows(IllegalArgumentException.class, () -> ew.unary(e, Elementwise.Unary.COPY, g, StridedView.contiguous(4), g,
                        StridedView.contiguous(1).batch(4, 0)));
            }
        }
    }

}
