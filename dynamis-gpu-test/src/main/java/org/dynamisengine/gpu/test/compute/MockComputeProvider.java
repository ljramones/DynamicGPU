package org.dynamisengine.gpu.test.compute;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.spi.*;
import java.nio.*;
import java.util.*;

/** Deterministic asynchronous mock; no native library is loaded. Only the conformance kernel is implemented. */
public final class MockComputeProvider implements GpuProvider {
    private final MockDriver driver;
    public MockComputeProvider() { this(new MockDriver()); }
    public MockComputeProvider(MockDriver driver) { this.driver = driver; }
    @Override public Backend backend() { return Backend.MOCK; }
    @Override public List<GpuAdapter> adapters() {
        return List.of(new GpuAdapter() {
            @Override public Backend backend() { return Backend.MOCK; }
            @Override public String id() { return "mock:0"; }
            @Override public String name() { return "Deterministic compute mock"; }
            @Override public GpuCapabilities capabilities() { return new GpuCapabilities(1L << 28, 1L << 28, 16, 16, 128,
                    new Dimensions(256, 256, 64), 256, new Dimensions(65535, 65535, 65535), Set.of("FP32", "INT32", "BOOL"), Set.of(), false); }
            @Override public GpuDevice open() { return new ComputeDevice(this, driver); }
        });
    }
    public static final class MockDriver implements ComputeDriver {
        public int allocated, released, pipelinesReleased, jobsClosed, pollsBeforeCompletion = 2;
        public boolean hold;
        /** Inject a single short backend reply for a transfer of this size. */
        public long truncateDownloadOfSize = -1;
        public ComputeException nextFailure;
        @Override public Object allocate(BufferDescriptor d) { allocated++; return ByteBuffer.allocate(Math.toIntExact(d.bytes())).order(ByteOrder.nativeOrder()); }
        public int imagesReleased, samplersReleased;
        @Override public boolean supportsImage(ImageDescriptor d) {
            return d.width() <= 4096 && d.height() <= 4096 && d.depth() <= 256 && d.bytes() <= 1L << 28;
        }
        @Override public Object createImage(ImageDescriptor d) { return ByteBuffer.allocate(Math.toIntExact(d.bytes())); }
        @Override public Object createSampler(SamplerDescriptor d) { return d; }
        @Override public void releaseImage(Object image) { imagesReleased++; }
        @Override public void releaseSampler(Object sampler) { samplersReleased++; }
        @Override public void releaseBuffer(Object b) { released++; }
        private static ByteBuffer region(Region r) { return ((ByteBuffer) r.allocation()).slice(Math.toIntExact(r.offset()), Math.toIntExact(r.bytes())).order(ByteOrder.nativeOrder()); }
        @Override public ByteBuffer map(Object b, long offset, long bytes, Access a) { return region(new Region(b, offset, bytes)); }
        @Override public void unmap(Object b, Access a) { }
        public final Map<String, PipelineLimits> compiledLimits = new HashMap<>();
        @Override public PipelineLimits pipelineLimits(Object pipeline, PipelineDescriptor descriptor, GpuCapabilities caps) {
            PipelineLimits limits = compiledLimits.get(descriptor.kernel().name());
            return limits != null ? limits : ComputeDriver.super.pipelineLimits(pipeline, descriptor, caps);
        }

        @Override public Object pipeline(PipelineDescriptor d) {
            if (d.kernel().executable(Backend.MOCK).format() != KernelBundle.Format.MOCK || !d.entryPoint().equals("vector_add"))
                throw new ComputeException(ComputeException.Code.NATIVE_ERROR, "Mock supports vector_add only");
            if (!d.specialization().isEmpty()) throw new ComputeException(ComputeException.Code.UNSUPPORTED, "Mock specialization unsupported");
            return d;
        }
        @Override public void releasePipeline(Object p) { pipelinesReleased++; }
        @Override public Prepared prepareOperations(List<? extends Operation> commands, boolean profile) { return new Unprepared(profile); }
        @Override public Job submitOperations(Prepared prepared, List<? extends Operation> commands, List<FenceOp> waits, List<FenceOp> signals) {
            return submitOperations(0, commands, false, waits, signals);
        }
        @Override public Job submitOperations(int queue, List<? extends Operation> commands, boolean profile, List<FenceOp> waits, List<FenceOp> signals) {
            if (queue != 0 || !waits.isEmpty() || !signals.isEmpty())
                throw new ComputeException(ComputeException.Code.UNSUPPORTED, "Mock has one queue and no fences");
            return scheduled(commands);
        }
        @Override public Job submit(List<Command> commands) { return scheduled(commands); }
        private Job scheduled(List<? extends Operation> commands) {
            ComputeException failure = nextFailure; nextFailure = null;
            return new Job() {
                int polls = pollsBeforeCompletion;
                boolean complete;
                @Override public GpuSubmission.Status poll() {
                    if (hold || polls-- > 0) return GpuSubmission.Status.PENDING;
                    if (failure != null) throw failure;
                    if (!complete) { for (var c : commands) execute(c); complete = true; }
                    return GpuSubmission.Status.COMPLETE;
                }
                @Override public void close() { jobsClosed++; }
            };
        }
        private void execute(Operation command) {
            switch (command) {
                case Upload u -> region(u.destination()).put(u.data());
                case Download d -> {
                    int bytes = Math.toIntExact(d.source().bytes());
                    if (truncateDownloadOfSize == bytes) { bytes--; truncateDownloadOfSize = -1; }
                    byte[] result = new byte[bytes];
                    region(d.source()).get(result);
                    d.result().complete(result);
                }
                case Copy c -> region(c.destination()).put(region(c.source()));
                case InitializeImage ignored -> { }
                case ImageCopy c -> {
                    var layout = c.region();
                    var descriptor = c.descriptor();
                    ByteBuffer bytes = region(c.buffer());
                    ByteBuffer image = (ByteBuffer) c.image();
                    int texel = descriptor.format().bytes();
                    for (int z = 0; z < layout.depth(); z++) {
                        for (int y = 0; y < layout.height(); y++) {
                            int pixel = ((layout.z() + z) * descriptor.height() + layout.y() + y) * descriptor.width() + layout.x();
                            int offset = Math.toIntExact(layout.offset() + (long)z * layout.slicePitch() + (long)y * layout.rowPitch());
                            int count = layout.width() * texel;
                            if (c.toImage()) image.put(pixel * texel, bytes, offset, count);
                            else bytes.put(offset, image, pixel * texel, count);
                        }
                    }
                }
                case Fill f -> { var b = region(f.destination()); while (b.hasRemaining()) b.putInt(f.pattern()); }
                case Dispatch d -> {
                    var buffers = new HashMap<Integer, ByteBuffer>(); for (var b : d.bindings()) buffers.put(b.slot(), region(b.region()));
                    int count = ByteBuffer.wrap(d.parameters()).order(ByteOrder.nativeOrder()).getInt();
                    long threads = d.groups().x() * (long) d.descriptor().localSize().x();
                    for (int i = 0; i < Math.min(count, threads); i++) buffers.get(2).putFloat(i * 4, buffers.get(0).getFloat(i * 4) + buffers.get(1).getFloat(i * 4));
                }
            }
        }
        @Override public void close() { }
    }
}
