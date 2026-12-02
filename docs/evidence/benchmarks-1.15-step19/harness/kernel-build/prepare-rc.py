from pathlib import Path
r=Path(__file__).parent/'exact-rc'
p=r/'dynamis-gpu-primitives/src/main/java/org/dynamisengine/gpu/primitives/AttentionF16.java'
s=p.read_text().replace('&& device.adapter().coreCount() == 40 && caps.minSubgroupSize() == 32 && caps.maxSubgroupSize() == 32','&& device.adapter().coreCount() == 40 && !org.dynamisengine.gpu.api.compute.kit.KitOptions.current().reproducible()\n                && caps.minSubgroupSize() == 32 && caps.maxSubgroupSize() == 32')
s=s.replace('&& s.keys() >= 32769 && s.keys() <= 32896\n                && !org.dynamisengine.gpu.api.compute.kit.KitOptions.current().reproducible();','&& s.keys() >= 32769 && s.keys() <= 32896;')
p.write_text(s)
p=r/'dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/DecodePipelineFallbackTest.java';s=p.read_text()
s=s.replace('import org.dynamisengine.gpu.api.compute.spi.ComputeDevice;', 'import org.dynamisengine.gpu.api.compute.kit.KitOptions;\nimport org.dynamisengine.gpu.api.compute.spi.ComputeDevice;')
q='''    private record TestAdapter(ComputeDriver driver) implements GpuAdapter {
        public Backend backend() { return Backend.METAL; }
        public String name() { return "test Metal"; }
        public String id() { return "test:metal"; }'''
v='''    @Test void exactPagedDecodeChecksBoundsLayoutsAndCreationMode() {
        var fast = new KitOptions(false, false);
        var reproducible = new KitOptions(true, false);
        var driver = new RecordingDriver();
        var metal = new TestAdapter(driver, Backend.METAL, "Apple M4 Max", 40, true);
        try (var device = metal.open();
             var exact = fast.call(() -> AttentionF16.create(device, Precision.FP16));
             var pinned = reproducible.call(() -> AttentionF16.create(device, Precision.FP16));
             var fp32 = fast.call(() -> AttentionF16.create(device, Precision.FP32))) {
            for (int n : new int[] {32768, 32769, 32896, 32897}) {
                var expected = n == 32769 || n == 32896 ? "attention.decode.exact256" : "attention.decode";
                assertEquals(expected, reproducible.call(() -> pagedDispatch(driver, device, exact, n, 64, false)));
            }
            assertEquals("attention.decode", fast.call(() -> pagedDispatch(driver, device, pinned, 32769, 64, false)));
            assertEquals("attention.decode", pagedDispatch(driver, device, exact, 32769, 64, true));
            assertEquals("attention.decode", pagedDispatch(driver, device, exact, 32769, 32, false));
            assertEquals("attention.decode", pagedDispatch(driver, device, fp32, 32769, 64, false));
            assertEquals(1, driver.attempts.stream().filter(a -> a.equals("attn_decode_wave_128_full256/4")).count());
        }
        assertEquals(1, driver.releasedExact);
    }

    @Test void exactPagedDecodeRespectsAdapterAndPipelineSupport() {
        var driver = new RecordingDriver();
        var fast = new KitOptions(false, false);
        var adapters = List.of(new TestAdapter(driver, Backend.METAL, "Apple M4 Max", 32, true),
                new TestAdapter(driver, Backend.METAL, "Apple M4", 40, true),
                new TestAdapter(driver, Backend.VULKAN, "Apple M4 Max", 40, true),
                new TestAdapter(driver, Backend.METAL, "Apple M4 Max", 40, false));
        for (var adapter : adapters) {
            try (var device = adapter.open();
                 var attention = fast.call(() -> AttentionF16.create(device, Precision.FP16))) {
                assertEquals("attention.decode", pagedDispatch(driver, device, attention, 32769, 64, false));
            }
        }
        assertFalse(driver.attempts.contains("attn_decode_wave_128_full256/4"));

        var m4 = new TestAdapter(driver, Backend.METAL, "Apple M4 Max", 40, true);
        driver.exactFailure = ComputeException.Code.UNSUPPORTED;
        try (var device = m4.open(); var attention = fast.call(() -> AttentionF16.create(device, Precision.FP16))) {
            assertEquals("attention.decode", pagedDispatch(driver, device, attention, 32769, 64, false));
            assertEquals("attention.decode", pagedDispatch(driver, device, attention, 32896, 64, false));
        }
        assertEquals(1, driver.attempts.stream().filter(a -> a.equals("attn_decode_wave_128_full256/4")).count());
        driver.exactFailure = ComputeException.Code.NATIVE_ERROR;
        try (var device = m4.open(); var attention = fast.call(() -> AttentionF16.create(device, Precision.FP16))) {
            var error = assertThrows(ComputeException.class, () -> pagedDispatch(driver, device, attention, 32769, 64, false));
            assertEquals(ComputeException.Code.NATIVE_ERROR, error.code());
        }
        assertEquals(0, driver.releasedExact);
    }

    private static String pagedDispatch(RecordingDriver driver, GpuDevice device, AttentionF16 attention, int keys, int page, boolean masked) {
        var config = new PagedKvCache.Config(1, 8, 128, page, Math.ceilDiv(keys, page));
        var shape = new AttentionF16.Shape(32, 1, keys, 128, (float) (1 / Math.sqrt(128)), true, 8, keys);
        var desc = new BufferDescriptor(shape.oBytes(Precision.FP32), Set.of(BufferUsage.STORAGE), Placement.PRIVATE);
        try (var cache = PagedKvCache.create(device, config); var sequence = cache.newSequence();
             var q = device.allocate(desc); var o = device.allocate(desc);
             var lengths = masked ? device.allocate(desc) : null; var encoder = device.encoder()) {
            cache.reserve(encoder, sequence, keys);
            attention.encode(encoder, q, cache, 0, sequence, o, shape, lengths, 1);
            try (var sub = device.queue().submit(encoder)) { assertTrue(sub.await(java.time.Duration.ofSeconds(1))); }
            var dispatch = driver.lastDecode;
            assertEquals(new Dimensions(1, 8, Math.ceilDiv(keys, 256)), dispatch.groups());
            assertEquals("attention.combine", driver.lastCombine);
            return dispatch.label();
        }
    }

    private record TestAdapter(ComputeDriver driver, Backend backend, String name, int coreCount, boolean subgroups) implements GpuAdapter {
        TestAdapter(ComputeDriver driver) { this(driver, Backend.METAL, "test Metal", 0, true); }
        public String id() { return "test:" + backend; }'''
assert q in s;s=s.replace(q,v).replace('Set.of(GpuCapabilities.SUBGROUP_ARITHMETIC), false, 32, 32, 32768);','subgroups ? Set.of(GpuCapabilities.SUBGROUP_ARITHMETIC) : Set.of(), false, 32, 32, 32768);')
s=s.replace('''        public Object pipeline(PipelineDescriptor d) {''','''        private final Object exactPipeline = new Object();
        Dispatch lastDecode;
        String lastCombine;
        int releasedExact;
        ComputeException.Code exactFailure;

        public Object pipeline(PipelineDescriptor d) {''')
s=s.replace('''                if (d.entryPoint().startsWith("attn_decode_wave_")) {''','''                if (d.entryPoint().equals("attn_decode_wave_128_full256")) {
                    if (exactFailure != null) throw new ComputeException(exactFailure, "injected full-partition compiler result");
                    return exactPipeline;
                }
                if (d.entryPoint().equals("attn_decode_wave_64_f32")) {''')
s=s.replace('public void releasePipeline(Object p) {}','public void releasePipeline(Object p) { if (p == exactPipeline) releasedExact++; }')
s=s.replace('throw new UnsupportedOperationException();','return ByteBuffer.allocate(Math.toIntExact(bytes));')
s=s.replace('''                if (command instanceof Dispatch d && d.descriptor().entryPoint().startsWith("attn_decode_"))
                    dispatched.add(d.descriptor().entryPoint());''','''                if (command instanceof Dispatch d && d.descriptor().entryPoint().startsWith("attn_decode_")) {
                    dispatched.add(d.descriptor().entryPoint());
                    lastDecode = d;
                }
                if (command instanceof Dispatch d && d.descriptor().entryPoint().startsWith("attn_combine"))
                    lastCombine = d.label();''')
p.write_text(s)
