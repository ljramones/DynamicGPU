package org.dynamisengine.gpu.texture;

import static org.junit.jupiter.api.Assertions.*;
import java.lang.foreign.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.*;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.texture.image.*;
import org.dynamisengine.texture.mip.*;
import org.junit.jupiter.api.*;

abstract class MipConformance {
    abstract GpuProvider provider();
    GpuDevice device;
    long bytes;
    int cases, levels;

    @BeforeEach void open() { device = provider().adapters().getFirst().open(); }
    @AfterEach void close(TestInfo info) {
        if (device != null) {
            System.out.printf("%s %s %s cases=%d levels=%d bytes=%d%n", device.adapter().backend(),
                    device.adapter().name(), info.getDisplayName(), cases, levels, bytes);
            device.close();
        }
    }

    static Image image(int w, int h, PixelFormat format, ColorSpace space) {
        int row = w * format.bytesPerPixel();
        int pitch = row + 3;
        byte[] data = new byte[h * pitch];
        new Random(42).nextBytes(data);
        if (format.bytesPerChannel() == 4) {
            var b = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
            var rng = new Random(235);
            int[] floats = {0xff800000,0x7f800000,0x7fc00001,0x3f800000,0x33000000,0x32ffffff,1,0xbf800000};
            for (int y = 0; y < h; y++) for (int x = 0; x < 4*w; x++) {
                int v = format.isFloat() ? (x % 3 == 0 ? floats[x % floats.length] : Float.floatToRawIntBits(rng.nextFloat()))
                        : rng.nextInt((1<<24)+3)-1;
                if (!format.isFloat() && x < 8) v = (1<<23) + (x == 4 ? 1 : 0);
                b.putInt(y*pitch + 4*x, v);
            }
        }
        return new Image(w,h,format,space,pitch,MemorySegment.ofArray(data));
    }

    static void compare(String label, int l, Image expected, Image got) {
        assertEquals(expected.width(), got.width());
        assertEquals(expected.height(), got.height());
        assertEquals(expected.format(), got.format());
        assertEquals(expected.colorSpace(), got.colorSpace());
        assertEquals(expected.rowStride(), got.rowStride());
        long at = expected.pixels().mismatch(got.pixels());
        if (at >= 0) {
            long row = at % expected.rowStride();
            fail("%s level=%d x=%d y=%d channel=%c byte=%d GPU=0x%02x CPU=0x%02x".formatted(label, l,
                    row / expected.format().bytesPerPixel(), at / expected.rowStride(),
                    "RGBA".charAt((int)(row % expected.format().bytesPerPixel() / expected.format().bytesPerChannel())),
                    row % expected.format().bytesPerChannel(), got.pixels().get(ValueLayout.JAVA_BYTE,at)&255,
                    expected.pixels().get(ValueLayout.JAVA_BYTE,at)&255));
        }
    }

    void checkChain(String label, MipChain cpu, MipChain gpu) {
        assertEquals(cpu.levels().size(), gpu.levels().size());
        for (int l = 0; l < cpu.levels().size(); ++l) {
            var expected = cpu.levels().get(l);
            compare(label, l, expected, gpu.levels().get(l));
            bytes += expected.pixels().byteSize();
            levels++;
        }
    }

    void check(Image image, MipSettings settings) {
        try (var arena = Arena.ofConfined(); var gpu = GpuMipGenerator.create(device, image.width(), image.height(),
                image.format(), image.colorSpace(), settings)) {
            var cpu = MipGenerator.generate(image, settings, arena);
            var result = gpu.generate(image, arena);
            String label = image.width()+"x"+image.height()+" "+image.format()+" "+image.colorSpace()+" "+settings;
            checkChain(label, cpu, result);
            cases++;
        }
    }

    @Test void squareRootsAtPerfectSquareBoundaries() {
        long maxRoot = 3037000499L;
        var roots = new TreeSet<Long>(List.of(0L, 1L, maxRoot-1, maxRoot));
        for (int bit = 0; bit < 32; bit++) for (int delta = -1; delta <= 1; delta++)
            roots.add((1L << bit) + delta);
        for (long k = 0; k <= 4096; k++) {
            roots.add(k);
            roots.add(k * maxRoot / 4096);
        }
        var numbers = new TreeSet<Long>(List.of(0L, Long.MAX_VALUE));
        for (long k : roots) for (int delta = -1; delta <= 1; delta++)
            if (k*k + delta >= 0) numbers.add(k*k + delta);
        int count = numbers.size();
        var values = ByteBuffer.allocate(count*8).order(ByteOrder.LITTLE_ENDIAN);
        numbers.forEach(values::putLong);
        var lib = KernelLibrary.load(getClass(), "probes", "kernels.properties", "dynamisgpu.texture.test.");
        var spec = lib.pipeline("root_probe", List.of(Access.READ,Access.WRITE), Set.of(GpuCapabilities.INT64), Set.of());
        try (var input = MipBuffers.shared(device, values.capacity(), BufferUsage.MAP_WRITE);
             var output = MipBuffers.shared(device, 4L*count, BufferUsage.MAP_READ);
             var pipeline = device.pipeline(spec); var e = device.encoder()) {
            MipBuffers.transfer(input,0,MemorySegment.ofArray(values.array()),Access.WRITE);
            e.dispatch(pipeline, Map.of(0,input,1,output), ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN)
                    .putInt(count).array(), new Dimensions(Math.ceilDiv(count,64),1,1));
            MipBuffers.submit(device,e);
            try (var mapping = output.map(Access.READ)) {
                var result = mapping.bytes().order(ByteOrder.LITTLE_ENDIAN);
                for (long n : numbers) assertEquals(java.math.BigInteger.valueOf(n).sqrt().longValueExact(),
                        Integer.toUnsignedLong(result.getInt()), "radicand " + n);
            }
        }
        cases += count;
        bytes += 4L*count;
    }

    @Test void convertsEverySource() {
        for (var f : PixelFormat.values()) {
            if (f.isSigned()) continue;
            for (var space : ColorSpace.values()) for (boolean normal : List.of(false,true)) {
                check(image(13,7,f,space), new MipSettings(MipSettings.Filter.BOX, MipSettings.EdgeMode.CLAMP,
                        true, OptionalDouble.empty(), normal, 1));
            }
        }
    }

    @Test void filtersEveryShape() {
        int[][] sizes = {{1,1},{1,67},{71,1},{13,7},{257,129},{256,256},{1024,1024}};
        for (int[] size : sizes) for (var filter : MipSettings.Filter.values())
            for (var edge : MipSettings.EdgeMode.values()) for (boolean weighted : List.of(false,true)) {
                check(image(size[0],size[1],PixelFormat.RGBA8_UNORM,ColorSpace.SRGB),
                        new MipSettings(filter,edge,weighted,OptionalDouble.empty(),false,2));
            }
    }

    @Test void preservesCoverageAndNormals() {
        for (double threshold : new double[]{0,.25,.5,.75,1}) for (var filter : MipSettings.Filter.values()) {
            check(image(65,39,PixelFormat.RGBA32_Q24,ColorSpace.LINEAR),
                    new MipSettings(filter,MipSettings.EdgeMode.WRAP,true,OptionalDouble.of(threshold),false,1));
            check(image(13,7,PixelFormat.RGBA32_Q24,ColorSpace.SRGB),
                    new MipSettings(filter,MipSettings.EdgeMode.MIRROR,true,OptionalDouble.of(threshold),true,1));
        }
    }
}
