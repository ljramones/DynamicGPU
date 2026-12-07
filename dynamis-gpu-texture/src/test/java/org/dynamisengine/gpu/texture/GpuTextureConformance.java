package org.dynamisengine.gpu.texture;

import static org.junit.jupiter.api.Assertions.*;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.Random;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.texture.bc.BlockDecoder;
import org.dynamisengine.texture.ktx2.VkFormat;
import org.junit.jupiter.api.*;

abstract class GpuTextureConformance {
    private static final byte SENTINEL = (byte) 0xa5;
    private static final int PREFIX = 5, ROW_PADDING = 3, SUFFIX = 7;
    private static final List<VkFormat> FORMATS = List.of(VkFormat.BC7_UNORM_BLOCK, VkFormat.BC7_SRGB_BLOCK);
    private GpuDevice device;
    private GpuTexture texture;
    private long checkedBytes;
    private String diagnostic;

    protected abstract GpuProvider provider();

    @BeforeEach void open() {
        var adapters = provider().adapters();
        assertFalse(adapters.isEmpty(), "required compute backend has no adapters");
        device = adapters.getFirst().open();
        texture = GpuTexture.create(device);
    }

    @AfterEach void close(TestInfo info) {
        if (device == null) return;
        try (var openDevice = device; var decoder = texture) {
            String result = diagnostic != null ? diagnostic : checkedBytes + " bytes compared";
            System.out.printf("%s %s %s: %s%n", openDevice.adapter().backend(), openDevice.adapter().name(),
                    info.getDisplayName(), result);
        }
    }

    private byte[] dispatch(byte[] blocks, int width, int height, VkFormat format) throws Exception {
        int stride = width + ROW_PADDING;
        int bytes = 4 * (PREFIX + height * stride + SUFFIX);
        try (var in = device.allocate(new BufferDescriptor(blocks.length,
                     Set.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
             var out = device.allocate(new BufferDescriptor(bytes, Set.of(BufferUsage.STORAGE,
                     BufferUsage.TRANSFER_SOURCE, BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
             var encoder = device.encoder()) {
            encoder.upload(in, blocks).fill(out, 0xa5a5a5a5);
            texture.encodeDecode(encoder, format, in, width, height, out, PREFIX, stride);
            var read = encoder.download(out);
            try (var sub = device.queue().submit(encoder)) {
                assertTrue(sub.await(Duration.ofMinutes(2)), "BC7 dispatch timeout");
            }
            return read.bytes();
        }
    }

    /** Compare RGBA bytes, including every guard texel. Padding coordinates are relative to the live image. */
    private void compare(String label, int level, int width, int stride, int offset, byte[] cpu, byte[] gpu) {
        assertEquals(cpu.length, gpu.length, label + " byte length");
        int i = Arrays.mismatch(cpu, gpu);
        if (i >= 0) {
            int texel = (i / 4) - offset;
            int x = Math.floorMod(texel, stride);
            int y = Math.floorDiv(texel, stride);
            fail("%s level=%d x=%d y=%d channel=%c GPU=0x%02x CPU=0x%02x%s".formatted(
                    label, level, x, y, "RGBA".charAt(i % 4), gpu[i] & 255, cpu[i] & 255,
                    x >= width ? " (row padding)" : ""));
        }
        checkedBytes += cpu.length;
    }

    private void check(String name, byte[] blocks, int width, int height, boolean readback) throws Exception {
        var data = MemorySegment.ofArray(blocks);
        int stride = width + ROW_PADDING;
        for (var format : FORMATS) {
            String label = name + " " + format;
            var cpu = BlockDecoder.decode(format, data, width, height);
            byte[] expected = new byte[4 * (PREFIX + height * stride + SUFFIX)];
            Arrays.fill(expected, SENTINEL);
            for (int row = 0; row < height; row++) {
                MemorySegment.copy(cpu.pixels(), row * cpu.rowStride(), MemorySegment.ofArray(expected),
                        4L * (PREFIX + row * stride), 4L * width);
            }
            var gpu = dispatch(blocks, width, height, format);
            int diff = Arrays.mismatch(expected, gpu);
            if (diff >= 0) {
                int pixel = diff / 4 - PREFIX;
                int x = Math.floorMod(pixel, stride), y = Math.floorDiv(pixel, stride);
                if (x < width && y >= 0 && y < height) {
                    int block = 16 * ((y / 4) * Math.ceilDiv(width, 4) + x / 4);
                    label += " block=" + HexFormat.of().formatHex(blocks, block, block + 16);
                }
            }
            compare(label, 0, width, stride, PREFIX, expected, gpu);
            if (readback) {
                var image = texture.decode(format, data, width, height);
                assertEquals(cpu.width(), image.width());
                assertEquals(cpu.height(), image.height());
                assertEquals(cpu.format(), image.format());
                assertEquals(cpu.colorSpace(), image.colorSpace());
                assertEquals(cpu.rowStride(), image.rowStride());
                compare(label, 0, width, width, 0, cpu.pixels().toArray(ValueLayout.JAVA_BYTE),
                        image.pixels().toArray(ValueLayout.JAVA_BYTE));
            }
        }
    }

    @Test void reportsPlantedByte() throws Exception {
        var gpu = dispatch(new byte[16], 2, 2, FORMATS.getFirst());
        byte[] cpu = new byte[gpu.length];
        Arrays.fill(cpu, SENTINEL);
        for (int y = 0; y < 2; y++) {
            int start = 4 * (PREFIX + y * (2 + ROW_PADDING));
            Arrays.fill(cpu, start, start + 8, (byte) 0);
        }
        compare("before planting", 3, 2, 2 + ROW_PADDING, PREFIX, cpu, gpu);
        // Reserved mode decodes to transparent black. Change blue at (1, 1) in the downloaded bytes.
        gpu[4 * (PREFIX + 2 + ROW_PADDING + 1) + 2] = 1;
        var error = assertThrows(AssertionError.class, () -> compare("planted", 3, 2, 2 + ROW_PADDING, PREFIX, cpu, gpu));
        assertEquals("planted level=3 x=1 y=1 channel=B GPU=0x01 CPU=0x00", error.getMessage());
        diagnostic = error.getMessage();
    }

    @Test void decodesCommittedFixtures() throws Exception {
        for (String name : List.of("albedo", "cutout", "normal", "solids")) {
            try (var input = getClass().getResourceAsStream("/bc7/" + name + ".dds")) {
                assertNotNull(input, name);
                byte[] dds = input.readAllBytes();
                var header = ByteBuffer.wrap(dds).order(ByteOrder.LITTLE_ENDIAN);
                assertEquals(0x20534444, header.getInt(0), "DDS magic");
                assertEquals(0x30315844, header.getInt(84), "DX10 header");
                int width = header.getInt(16), height = header.getInt(12);
                check(name, Arrays.copyOfRange(dds, 148, dds.length), width, height, true);
            }
        }
    }

    @Test void decodesRandomBlocksInEveryMode() throws Exception {
        byte[] blocks = new byte[100_000 * 16];
        new Random(42).nextBytes(blocks);
        int[] counts = new int[9];
        for (int i = 0; i < blocks.length; i += 16) {
            int prefix = blocks[i] & 255;
            counts[prefix == 0 ? 8 : Integer.numberOfTrailingZeros(prefix)]++;
        }
        for (int count : counts) assertTrue(count > 0, "mode counts " + Arrays.toString(counts));
        check("seed=42 modes=" + Arrays.toString(counts), blocks, 1600, 1000, false);
        diagnostic = checkedBytes + " bytes compared, mode counts 0–7 and reserved " + Arrays.toString(counts);
    }

    @Test void cropsPartialEdgeBlocks() throws Exception {
        var random = new Random(97);
        for (int[] size : List.of(new int[]{1, 1}, new int[]{5, 3}, new int[]{13, 7})) {
            byte[] blocks = new byte[16 * Math.ceilDiv(size[0], 4) * Math.ceilDiv(size[1], 4)];
            random.nextBytes(blocks);
            check(size[0] + "x" + size[1], blocks, size[0], size[1], true);
        }
    }
}
