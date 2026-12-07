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
            checkQuantization(label, gpu, cpu, gpu.plan().threshold() < 0 ? 1 << 23 : gpu.plan().threshold());
            cases++;
        }
    }

    private void checkQuantization(String label, GpuMipGenerator gpu, MipChain cpu, int threshold) {
        for (var format : List.of(PixelFormat.RGBA8_UNORM,PixelFormat.R8_UNORM,PixelFormat.RG8_UNORM,
                PixelFormat.R8_SNORM,PixelFormat.RG8_SNORM)) {
            for (var space : ColorSpace.values()) {
                if (space == ColorSpace.SRGB && format != PixelFormat.RGBA8_UNORM) continue;
                try (var temp = Arena.ofConfined()) {
                    var chain = new MipChain(cpu.levels(), temp);
                    checkChain(label+" "+format+" "+space, Quantize.to8(chain,format,space),
                            gpu.quantize(format,space,temp));
                    if (format == PixelFormat.RGBA8_UNORM) checkChain(label+" cutout "+space,
                            Quantize.toCutoutRgba8(chain,space,threshold),gpu.quantizeCutout(space,threshold,temp));
                }
            }
        }
    }

    @Test void encodesIntoGuardedPackedBuffers() {
        var source = image(5,3,PixelFormat.RGBA32_Q24,ColorSpace.LINEAR);
        var settings = MipSettings.defaults();
        try (var arena = Arena.ofConfined();
             var gpu = GpuMipGenerator.create(device,5,3,source.format(),source.colorSpace(),settings);
             var input = gpu.upload(source); var e = device.encoder();
             var output = MipBuffers.shared(device,1024,BufferUsage.MAP_READ);
             var region = output.slice(256,64)) {
            var cpu = MipGenerator.generate(source,settings,arena);
            var reference = Quantize.to8(cpu,PixelFormat.R8_SNORM,ColorSpace.LINEAR).levels().getFirst();
            e.fill(output,0xa5a5a5a5);
            gpu.encodeGenerate(e,input);
            gpu.encodeQuantize(e,0,PixelFormat.R8_SNORM,ColorSpace.LINEAR,region);
            MipBuffers.submit(device,e);
            checkChain("device levels",cpu,gpu.readback(arena));
            byte[] expected = new byte[1024];
            Arrays.fill(expected,(byte)0xa5);
            MemorySegment.copy(reference.pixels(),0,MemorySegment.ofArray(expected),256,15);
            try (var mapping = output.map(Access.READ)) {
                assertEquals(-1, MemorySegment.ofBuffer(mapping.bytes()).mismatch(MemorySegment.ofArray(expected)),
                        "encoded bytes, tail of last word, prefix and suffix");
            }
            bytes += expected.length;
            cases++;
        }
    }

    @Test void committedMipCrops() throws Exception {
        for (String name : List.of("albedo","plant-leaves","normal","roughness")) {
            boolean normal = name.equals("normal"), data = name.equals("roughness");
            try (var arena = Arena.ofConfined(); var stream = getClass().getResourceAsStream("/mip/" + name + ".png")) {
                assertNotNull(stream);
                var options = new org.dynamisengine.texture.decode.DecodeOptions(DecodeLimits.DEFAULT,
                        Optional.of(normal || data ? ColorSpace.LINEAR : ColorSpace.SRGB),arena);
                var source = org.dynamisengine.texture.decode.ImageDecoders.decode(stream,name,options).image();
                for (var filter : MipSettings.Filter.values())
                    check(source,new MipSettings(filter,MipSettings.EdgeMode.CLAMP,!normal && !data,
                            name.equals("plant-leaves") ? OptionalDouble.of(.5) : OptionalDouble.empty(),normal,2));
            }
        }
    }

    @Test void rejectsSignedAndHdrSources() {
        for (var signed : List.of(PixelFormat.R8_SNORM,PixelFormat.RG8_SNORM)) {
            var source = image(1,1,signed,ColorSpace.LINEAR);
            var oracle = assertThrows(IllegalArgumentException.class, () -> MipGenerator.generate(source,MipSettings.defaults()));
            var error = assertThrows(IllegalArgumentException.class, () -> GpuMipGenerator.create(device,1,1,signed,
                    ColorSpace.LINEAR,MipSettings.defaults()));
            assertEquals(oracle.getMessage(),error.getMessage());
            cases++;
        }
        assertThrows(UnsupportedOperationException.class, () -> GpuMipGenerator.create(device,1,1,PixelFormat.RGBA32_SFLOAT,
                ColorSpace.LINEAR,MipSettings.defaults(),GpuMipGenerator.DynamicRange.HDR));
        cases++;
    }

    @Test
    @org.junit.jupiter.api.condition.EnabledIfSystemProperty(named="texture.corpus", matches=".+")
    void corpus() throws Exception {
        var root = java.nio.file.Path.of(System.getProperty("texture.corpus"));
        var manifest = java.nio.file.Path.of(System.getProperty("texture.corpus.manifest"));
        var digest = java.security.MessageDigest.getInstance("SHA-256");
        assertEquals("268d1410fdd7df64f79c57a83eaca86c60b54f33e6981f3dad825903a975c12f",
                HexFormat.of().formatHex(digest.digest(java.nio.file.Files.readAllBytes(manifest))));
        var rows = java.nio.file.Files.readAllLines(manifest);
        assertEquals(13,rows.size());
        for (String row : rows.subList(1, rows.size())) {
            String[] fields = row.split("\t");
            var path = root.resolve(fields[0]);
            assertEquals(fields[3],HexFormat.of().formatHex(digest.digest(java.nio.file.Files.readAllBytes(path))),fields[0]);
            boolean normal = fields[1].equals("normal"), data = fields[1].equals("data");
            boolean cutout = fields[1].equals("cutout");
            try (var arena = Arena.ofConfined()) {
                var options = new org.dynamisengine.texture.decode.DecodeOptions(DecodeLimits.DEFAULT,
                        Optional.of(normal || data ? ColorSpace.LINEAR : ColorSpace.SRGB), arena);
                var source = org.dynamisengine.texture.decode.ImageDecoders.decode(path,options).image();
                for (var filter : MipSettings.Filter.values()) {
                    check(source,new MipSettings(filter,MipSettings.EdgeMode.CLAMP,!normal && !data,
                            cutout ? OptionalDouble.of(.5) : OptionalDouble.empty(),normal,4));
                }
                System.out.printf("corpus %s %s levelsCompared=%d bytesCompared=%d%n",fields[0], fields[1],levels,bytes);
            }
        }
    }

    @Test void negativeQ24SourceMatchesReleasedClamp() {
        var input = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN).putInt(-1).array();
        var image = new Image(1,1,PixelFormat.RGBA32_Q24,ColorSpace.LINEAR,16,MemorySegment.ofArray(input));
        try (var arena = Arena.ofConfined();
             var gpu = GpuMipGenerator.create(device,1,1,image.format(),image.colorSpace(),MipSettings.defaults())) {
            var expected = MipGenerator.baseLevel(image,MipSettings.defaults(),arena);
            assertArrayEquals(new byte[16],expected.pixels().toArray(ValueLayout.JAVA_BYTE));
            compare("negative Q24 source",0,expected,gpu.generate(image,arena).levels().getFirst());
            cases=1;
            levels=1;
            bytes=16;
        }
    }

    @Test void benchmarkProbesMatchIntegerReferences() {
        var lib = KernelLibrary.load(getClass(),"probes","kernels.properties","dynamisgpu.texture.test.");
        int width = 256, vectorsPerGroup = 32;
        var inputBytes = ByteBuffer.allocate(4*width).order(ByteOrder.LITTLE_ENDIAN);
        var random = new Random(42);
        for (int i = 0; i < width; i++) inputBytes.putInt(random.nextInt());
        var segment = MemorySegment.ofArray(inputBytes.array());
        var image = new Image(width,1,PixelFormat.RGBA8_UNORM,ColorSpace.SRGB,4L*width,segment);
        var plan = MipGenerator.plan(width,1,image.format(),image.colorSpace(),MipSettings.defaults());
        var types = Set.of(GpuCapabilities.INT32);
        try (var arena = Arena.ofConfined(); var input = MipBuffers.shared(device,segment.byteSize(),BufferUsage.MAP_WRITE);
             var sums = MipBuffers.shared(device,8,BufferUsage.MAP_READ);
             var pixels = MipBuffers.shared(device,16L*width,BufferUsage.MAP_READ);
             var table = MipBuffers.shared(device,1024,BufferUsage.MAP_WRITE);
             var stream = device.pipeline(lib.pipeline("stream_probe",List.of(Access.READ,Access.WRITE),types,Set.of()));
             var base = device.pipeline(lib.pipeline("rgba8_base_probe",List.of(Access.READ,Access.READ,Access.WRITE),types,Set.of()));
             var e = device.encoder()) {
            MipBuffers.transfer(input,0,segment,Access.WRITE);
            MipBuffers.transfer(table,0,MipTables.littleEndian(plan.srgb8ToLinear()),Access.WRITE);
            e.dispatch(stream,Map.of(0,input,1,sums),
                    ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(vectorsPerGroup).array(),new Dimensions(2,1,1));
            e.dispatch(base,Map.of(0,input,1,table,2,pixels),
                    ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(width).array(),new Dimensions(4,1,1));
            MipBuffers.submit(device,e);
            try (var read = sums.map(Access.READ)) {
                for (int group=0; group<2; group++) {
                    int sum=0;
                    for (int i=0; i<4*vectorsPerGroup; i++)
                        sum += inputBytes.getInt(4*(group*4*vectorsPerGroup+i));
                    assertEquals(sum,read.bytes().order(ByteOrder.LITTLE_ENDIAN).getInt(4*group));
                }
            }
            compare("packed RGBA8 timing control",0,MipGenerator.baseLevel(image,plan.settings(),arena),
                    MipBuffers.read(pixels,width,1,PixelFormat.RGBA32_Q24,ColorSpace.LINEAR,arena));
            cases=2;
            bytes=8+16L*width;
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
