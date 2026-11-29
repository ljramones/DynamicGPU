package org.dynamisengine.gpu.primitives;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.SplittableRandom;
import org.dynamisengine.gpu.api.compute.DispatchTiming;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.api.compute.kit.KitOptions;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

@EnabledIfSystemProperty(named = "compute.metal.required", matches = "true")
class MetalQuantizedTest extends QuantizedConformance {
    @Override protected GpuProvider provider() { return new org.dynamisengine.gpu.metal.MetalProvider(); }

    @Test void packedDownMatchesFixedOrderWithResidual() {
        Assumptions.assumeTrue("Apple M4 Max".equals(device.adapter().name()) && device.adapter().coreCount() == 40);
        var input = GemmF16.Input.FP16;
        var skinny = QuantizedGemm.Algorithm.SKINNY;
        var epilogue = GemmF16.Epilogue.NONE.withResidual();
        var random = new SplittableRandom(17121);
        var shape = GemmF16.Shape.ofTransposedB(1, 4096, 14336, 1, 0);
        var small = GemmF16.Shape.ofTransposedB(1, 8, shape.k(), 1, 0);
        short[] x = activations(input, shape.k(), random);
        x[0] = 0; x[1] = (short) 0x8000; x[2] = 1;
        short[] residual = activations(input, shape.n(), random);
        for (int i = small.n(); i < residual.length; i++) residual[i] = residual[i % small.n()];
        try (var auto = QuantizedGemm.create(device, input, Precision.FP16);
             var forced = QuantizedGemm.create(device, skinny, input, Precision.FP16)) {
            for (var format : List.of(QuantizedMatrix.Format.Q4K, QuantizedMatrix.Format.Q6K)) {
                var weights = new QuantizedMatrix(format, 256, shape.n(), shape.k());
                var patterns = new QuantizedMatrix(format, 256, small.n(), small.k());
                byte[] compact = patterns.quantize(QuantizedMatrixTest.random(small.n() * small.k(), random, 0.125));
                if (format == QuantizedMatrix.Format.Q6K) {
                    for (int i = Math.toIntExact(patterns.parameterOffset()); i < compact.length; i += 20)
                        compact[i + 4] = -97;   // exercise signed per-sub-block scales
                }
                short[] expected = new short[small.n()];
                QuantizedGemm.referenceF16(skinny, GemmF16.Elements.fp16(x), patterns, compact, expected,
                        small, epilogue, null, null, residual);
                try (var a = buffer(2L * shape.k()); var w = buffer(weights.bytes()); var r = buffer(2L * shape.n());
                     var c = buffer(2L * shape.n()); var e = device.encoder()) {
                    e.profile().upload(a, halfBytes(x)).upload(w, repeatKRows(weights, patterns, compact)).upload(r, halfBytes(residual));
                    auto.encode(e, a, weights, w, c, shape, epilogue, null, null, r);
                    var direct = e.download(c);
                    forced.encode(e, a, weights, w, c, shape, epilogue, null, null, r);
                    var stock = e.download(c);
                    new KitOptions(true, false).run(() -> auto.encode(e, a, weights, w, c, shape, epilogue, null, null, r));
                    String label = format == QuantizedMatrix.Format.Q4K ? "qgemm.skinny.q4k.down" : "qgemm.skinny.q6k.down";
                    try (var sub = device.queue().submit(e)) {
                        assertTrue(sub.await(WAIT));
                        assertEquals(List.of(label, "qgemm.skinny", "qgemm.tiled"),
                                sub.dispatchTimings().stream().map(DispatchTiming::label).toList());
                    }
                    assertArrayEquals(stock.bytes(), direct.bytes());
                    var actual = ByteBuffer.wrap(direct.bytes()).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer();
                    for (int i = 0; i < shape.n(); i++) assertEquals(expected[i % small.n()], actual.get(i));
                }
            }
        }
    }

    @Test void packedKvMatchesCpuAndHonoursForcedAndReproducibleRouting() {
        Assumptions.assumeTrue("Apple M4 Max".equals(device.adapter().name()) && device.adapter().coreCount() == 40);
        var shape = GemmF16.Shape.ofTransposedB(1, 1024, 4096, 1, 0);
        var scaled = GemmF16.Shape.ofTransposedB(1, 1024, 4096, 0.5f, 0);
        var rng = new SplittableRandom(1700419);
        var skinny = QuantizedGemm.Algorithm.SKINNY;
        var input = GemmF16.Input.FP16;
        short[] x = activations(input, shape.k(), rng);
        x[0] = 0; x[1] = (short) 0x8000; x[2] = 1;
        try (var auto = QuantizedGemm.create(device, input, Precision.FP16);
             var stock = QuantizedGemm.create(device, skinny, input, Precision.FP16)) {
            for (var format : List.of(QuantizedMatrix.Format.Q4K, QuantizedMatrix.Format.Q6K)) {
                var w = new QuantizedMatrix(format, 256, shape.n(), shape.k());
                byte[] packed = w.quantize(QuantizedMatrixTest.random(shape.n() * shape.k(), rng, 0.125));
                if (format == QuantizedMatrix.Format.Q6K) {
                    for (int i = Math.toIntExact(w.parameterOffset()); i < packed.length; i += 20)
                        packed[i + 4] = -101;
                }
                short[] expected = new short[shape.n()];
                QuantizedGemm.referenceF16(skinny, GemmF16.Elements.fp16(x), w, packed, expected,
                        shape, GemmF16.Epilogue.NONE, null, null, null);
                try (var a = buffer(2L * shape.k()); var weights = buffer(w.bytes());
                     var c = buffer(2L * shape.n()); var e = device.encoder()) {
                    e.profile().upload(a, halfBytes(x)).upload(weights, packed);
                    auto.encode(e, a, w, weights, c, shape);
                    var direct = e.download(c);
                    stock.encode(e, a, w, weights, c, shape);
                    var forced = e.download(c);
                    new KitOptions(true, false).run(() -> auto.encode(e, a, w, weights, c, shape));
                    auto.encode(e, a, w, weights, c, scaled);
                    String label = format == QuantizedMatrix.Format.Q4K ? "qgemm.skinny.q4k.kv" : "qgemm.skinny.q6k.kv";
                    try (var sub = device.queue().submit(e)) {
                        assertTrue(sub.await(WAIT));
                        assertEquals(List.of(label, "qgemm.skinny", "qgemm.tiled", "qgemm.skinny"),
                                sub.dispatchTimings().stream().map(DispatchTiming::label).toList());
                    }
                    assertArrayEquals(halfBytes(expected), direct.bytes());
                    assertArrayEquals(forced.bytes(), direct.bytes());
                }
            }
        }
    }
}
