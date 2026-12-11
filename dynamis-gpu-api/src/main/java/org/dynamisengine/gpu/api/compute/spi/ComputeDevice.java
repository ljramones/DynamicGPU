package org.dynamisengine.gpu.api.compute.spi;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.ReplayBounds;
import java.nio.ByteBuffer;
import java.time.Duration;
import java.util.*;
import java.util.concurrent.locks.LockSupport;
import static org.dynamisengine.gpu.api.compute.ComputeException.Code.*;
import static org.dynamisengine.gpu.api.compute.spi.ComputeDriver.*;

/** Shared validation, queue ordering, ownership, and retirement for native backends and mocks. */
public final class ComputeDevice implements GpuDevice {
    private final GpuAdapter adapter;
    private final ComputeDriver driver;
    private final Thread owner = Thread.currentThread();
    private final Set<Resource> resources = Collections.newSetFromMap(new IdentityHashMap<>());
    private final Set<AutoCloseable> handles = Collections.newSetFromMap(new IdentityHashMap<>());
    /** Per queue (0 compute, 1 transfer), its submissions in submission order. */
    private final List<ArrayDeque<Submission>> queuesPending = List.of(new ArrayDeque<>(), new ArrayDeque<>());
    private Queue computeQueue, transferQueue;
    private ComputeException queueFailure;
    /** Live buffers and requested bytes per memory class (BufferDescriptor.label). */
    private final Map<String, long[]> memoryClasses = new TreeMap<>();
    private boolean closed;
    private Set<String> measuredFeatures; // null until FeatureProbe has run on this device

    public ComputeDevice(GpuAdapter adapter, ComputeDriver driver) {
        this.adapter = Objects.requireNonNull(adapter); this.driver = Objects.requireNonNull(driver);
    }
    private void thread() {
        if (Thread.currentThread() != owner) throw new IllegalStateException("Device operations require owner thread " + owner.getName());
    }
    private void check() { thread(); if (closed) throw new ComputeException(CLOSED, "Device is closed"); }
    private static void require(boolean valid, String detail) { if (!valid) throw new ComputeException(INVALID_ARGUMENT, detail); }
    private static void range(long offset, long length, long size) {
        require(offset >= 0 && length > 0 && offset <= size && length <= size - offset, "Byte range outside allocation");
    }
    @Override public GpuAdapter adapter() { return adapter; }
    /**
     * The adapter's capabilities plus the shader features measured on this device ({@link GpuCapabilities#FUSED_FMA}).
     * The first call on the owner thread runs a one-dispatch probe and waits for it; later calls are free. Called on
     * another thread or after close before that, it returns the adapter's capabilities.
     */
    @Override public GpuCapabilities capabilities() {
        if (measuredFeatures == null) {
            if (Thread.currentThread() != owner || closed) return adapter.capabilities();
            measuredFeatures = Set.of(); // the probe's own calls see the adapter capabilities
            measuredFeatures = FeatureProbe.measure(this);
        }
        return measuredFeatures.isEmpty() ? adapter.capabilities() : adapter.capabilities().withShaderFeatures(measuredFeatures);
    }
    /** Limits for validation; reading them never runs the feature probe. */
    private GpuCapabilities limits() { return adapter.capabilities(); }
    @Override public MemoryStats memoryStats() { check(); return driver.memoryStats(); }
    @Override public Map<String, MemoryUse> memoryByLabel() {
        check(); Map<String, MemoryUse> m = new TreeMap<>();
        memoryClasses.forEach((k, v) -> m.put(k, new MemoryUse(v[0], v[1]))); return Collections.unmodifiableMap(m);
    }
    @Override public GpuBuffer allocate(BufferDescriptor descriptor) {
        check(); require(descriptor.bytes() <= limits().maxBufferBytes(), "Buffer exceeds device allocation limit");
        var resource = new Resource(driver.allocate(descriptor), driver::releaseBuffer);
        resource.memoryClass = descriptor.label(); resource.bytes = descriptor.bytes();
        var use = memoryClasses.computeIfAbsent(descriptor.label(), k -> new long[2]); use[0]++; use[1] += descriptor.bytes();
        return new Buffer(resource, descriptor, 0, descriptor.bytes());
    }
    @Override public boolean supportsImage(ImageDescriptor descriptor) {
        check(); return driver.supportsImage(descriptor);
    }
    @Override public boolean supportsSampling(ImageDescriptor descriptor, SamplerDescriptor sampler) {
        check(); return driver.supportsSampling(descriptor, sampler);
    }
    @Override public GpuImage createImage(ImageDescriptor descriptor) {
        if (!supportsImage(descriptor)) throw new ComputeException(UNSUPPORTED, "Unsupported image: " + descriptor);
        progress();
        Image image = new Image(new Resource(driver.createImage(descriptor), driver::releaseImage), descriptor);
        if (driver.needsImageInitialization()) {
            // Queue the initial layout transition before any use on the renderer's queue.
            try (var encoder = new Encoder()) {
                encoder.retain(image.resource);
                encoder.add(new InitializeImage(image.resource.nativeObject), image.resource);
                queue().submit(encoder);
            } catch (RuntimeException | Error failure) { image.close(); throw failure; }
        }
        return image;
    }
    @Override public GpuSampler createSampler(SamplerDescriptor descriptor) {
        check();
        return new Sampler(new Resource(driver.createSampler(descriptor), driver::releaseSampler), descriptor);
    }
    private abstract class Owned<D> implements AutoCloseable {
        final Resource resource;
        final D descriptor;
        boolean closed;
        Owned(Resource resource, D descriptor) {
            this.resource = resource;
            this.descriptor = descriptor;
            resource.retain();
            handles.add(this);
        }
        public GpuDevice device() { return ComputeDevice.this; }
        public D descriptor() { return descriptor; }
        void valid() { check(); if (closed) throw new ComputeException(CLOSED, "Resource handle is closed"); }
        @Override public void close() {
            thread();
            if (!closed) { closed = true; handles.remove(this); resource.release(); }
        }
    }
    private final class Image extends Owned<ImageDescriptor> implements GpuImage {
        Image(Resource resource, ImageDescriptor descriptor) { super(resource, descriptor); }
        @Override public GpuImage retain() { valid(); return new Image(resource, descriptor); }
    }
    private final class Sampler extends Owned<SamplerDescriptor> implements GpuSampler {
        Sampler(Resource resource, SamplerDescriptor descriptor) { super(resource, descriptor); }
        @Override public GpuSampler retain() { valid(); return new Sampler(resource, descriptor); }
    }
    private Image image(GpuImage value) {
        require(value instanceof Image && value.device() == this, "Foreign image");
        Image image = (Image) value;
        image.valid();
        return image;
    }
    @Override public GpuComputePipeline pipeline(PipelineDescriptor descriptor) {
        check(); var caps = descriptor.requiredFeatures().isEmpty() ? limits() : capabilities(); var layout = descriptor.layout();
        descriptor.kernel().executable(adapter.backend());
        if (!caps.dataTypes().containsAll(descriptor.requiredDataTypes()) || !caps.shaderFeatures().containsAll(descriptor.requiredFeatures()))
            throw new ComputeException(UNSUPPORTED, adapter.name() + " lacks requested data types/features: " + descriptor.requiredDataTypes() + " / " + descriptor.requiredFeatures());
        require(layout.parameterBytes() <= caps.maxParameterBytes(), "Scalar parameter block exceeds device limit");
        require(layout.buffers().size() <= caps.maxBufferBindings()
                && layout.buffers().stream().allMatch(b -> b.slot() < caps.maxBufferBindings()), "Buffer binding slots exceed device limit");
        require(layout.parameterSlot() <= caps.maxBufferBindings(), "Parameter binding slot exceeds device limit");
        caps.validateGroups(descriptor.localSize(), new Dimensions(1, 1, 1));
        Object handle = driver.pipeline(descriptor);
        var pipeline = new Pipeline(new Resource(handle, driver::releasePipeline), descriptor);
        // The group-shared (threadgroup) memory the compiled kernel declares, plus any requested at dispatch (none: the
        // API has no dynamic group-shared memory yet), must fit the device. Metal runs an over-budget kernel anyway unless
        // its API validation layer is on, so this check is made here, for every backend, when the size is known. It reads
        // the compiled pipeline with the capabilities chosen above, not through Pipeline.limits(), whose device
        // capabilities would run the feature probe (GPU work) for a pipeline that requires no features.
        long declared;
        try {
            declared = driver.pipelineLimits(handle, descriptor, caps).groupSharedBytes();
        } catch (RuntimeException | Error failure) {
            pipeline.close();
            throw failure;
        }
        long dynamic = 0;
        if (declared >= 0 && declared + dynamic > caps.maxGroupSharedBytes()) {
            pipeline.close();
            throw new ComputeException(RESOURCE_EXHAUSTED, "Kernel " + descriptor.entryPoint() + " declares " + declared
                    + " bytes of group-shared memory; " + adapter.name() + " allows " + caps.maxGroupSharedBytes());
        }
        return pipeline;
    }
    @Override public GpuCommandEncoder encoder() { check(); return new Encoder(); }
    @Override public GpuFence fence() { check(); return new Fence(driver.fence()); }
    @Override public GpuInterop interop() {
        check(); driver.nativeDevice();   // UNSUPPORTED here, not on first use, for a backend without interop
        return new GpuInterop() {
            @Override public NativeDevice nativeDevice() { check(); return driver.nativeDevice(); }
            @Override public NativeImage nativeImage(GpuImage value) { return driver.nativeImage(image(value).resource.nativeObject); }
            @Override public long nativeSampler(GpuSampler value) {
                require(value instanceof Sampler && value.device() == ComputeDevice.this, "Foreign sampler");
                Sampler sampler = (Sampler) value;
                sampler.valid();
                return driver.nativeSampler(sampler.resource.nativeObject);
            }
            @Override public NativeBuffer nativeBuffer(GpuBuffer buffer) { Buffer b = buffer(buffer); return driver.nativeBuffer(b.resource.nativeObject, b.offset, b.bytes); }
            @Override public long nativeFence(GpuFence fence) { return driver.nativeFence(fence(fence).nativeObject); }
            @Override public AutoCloseable recordInto(GpuCommandEncoder encoder, long commandBuffer) {
                check();
                require(encoder instanceof ComputeDevice.Encoder && handles.contains(encoder), "Foreign or consumed encoder");
                Encoder e = (Encoder) encoder; e.valid();
                require(e.batchStorage == null && e.errorChecks.isEmpty() && e.commands.stream().noneMatch(c -> c instanceof Download), "External recordings hold no readbacks");
                require(e.waits.isEmpty() && e.signals.isEmpty(), "External recordings take no fence operations: the caller's submission orders them");
                var prepared = driver.recordOperationsInto(commandBuffer, List.copyOf(e.commands));
                e.consumed = true; handles.remove(e);
                // the resources stay in use (recorded) until the caller says its command buffer has completed
                AutoCloseable[] self = new AutoCloseable[1];
                self[0] = new AutoCloseable() {
                    boolean done;
                    @Override public void close() {
                        thread(); if (done) return; done = true; handles.remove(self[0]);
                        try { prepared.close(); } finally { e.release(); e.commands.clear(); }
                    }
                };
                handles.add(self[0]); return self[0];
            }
        };
    }
    @Override public GpuArena arena(BufferDescriptor descriptor) {
        check(); Buffer backing = (Buffer) allocate(descriptor); backing.resource.arena = true; return new Arena(backing);
    }

    /** A transient arena: stack-like scopes of slices over one backing buffer. */
    private final class Arena implements GpuArena {
        final Buffer backing;
        final List<ArenaScope> open = new ArrayList<>();
        long top, highWater;
        boolean closed;
        Arena(Buffer backing) { this.backing = backing; handles.add(this); }
        @Override public Scope scope() {
            check(); if (closed) throw new ComputeException(CLOSED, "Arena is closed");
            var scope = new ArenaScope(this, top); open.add(scope); return scope;
        }
        @Override public long capacity() { return backing.bytes; }
        @Override public long used() { return top; }
        @Override public long highWater() { return highWater; }
        @Override public void close() {
            thread(); if (closed) return;
            for (var scope : List.copyOf(open).reversed()) scope.close();
            closed = true; handles.remove(this); backing.close();   // the storage stays until in-flight work completes
        }
    }
    private final class ArenaScope implements GpuArena.Scope {
        final Arena arena; final long start;
        final List<Buffer> buffers = new ArrayList<>();
        boolean closed;
        ArenaScope(Arena arena, long start) { this.arena = arena; this.start = start; handles.add(this); }
        @Override public GpuBuffer allocate(long bytes) {
            check(); if (closed) throw new ComputeException(CLOSED, "Arena scope is closed");
            require(arena.open.getLast() == this, "Only the innermost open scope of an arena allocates");
            require(bytes > 0, "Arena allocations must be positive");
            long align = Math.max(4, limits().storageOffsetAlignment());
            long offset = (arena.top + align - 1) / align * align;
            if (offset + bytes > arena.backing.bytes)
                throw new ComputeException(RESOURCE_EXHAUSTED, "Arena of " + arena.backing.bytes + " bytes cannot fit " + bytes + " more at " + offset);
            arena.top = offset + bytes; arena.highWater = Math.max(arena.highWater, arena.top);
            var b = (Buffer) arena.backing.slice(offset, bytes); buffers.add(b); return b;
        }
        @Override public void close() {
            thread(); if (closed) return;
            while (arena.open.getLast() != this) arena.open.getLast().close();   // inner scopes close first
            closed = true; handles.remove(this); arena.open.removeLast();
            buffers.forEach(Buffer::close); buffers.clear(); arena.top = start;
        }
    }

    /** A timeline fence; pending submissions that wait on or signal it keep its native object alive. */
    private final class Fence implements GpuFence {
        final Object nativeObject;
        int users;
        boolean closed;
        Fence(Object nativeObject) { this.nativeObject = nativeObject; handles.add(this); }
        void valid() { check(); if (closed) throw new ComputeException(CLOSED, "Fence is closed"); }
        @Override public long value() { valid(); return driver.fenceValue(nativeObject); }
        @Override public void signal(long value) {
            valid(); require(value >= driver.fenceValue(nativeObject), "Fence values only grow"); driver.signalFence(nativeObject, value);
        }
        @Override public boolean await(long value, Duration timeout) {
            valid(); long budget; try { budget = timeout.toNanos(); } catch (ArithmeticException ex) { budget = Long.MAX_VALUE; }
            long start = System.nanoTime();
            while (driver.fenceValue(nativeObject) < value) {
                long left = budget - (System.nanoTime() - start);
                if (left <= 0) return false;
                driver.awaitFence(nativeObject, value, Math.min(left, 10_000_000L));
                progress();
            }
            return true;
        }
        void retain() { users++; }
        void release() { if (--users == 0 && closed) driver.releaseFence(nativeObject); }
        @Override public void close() { thread(); if (!closed) { closed = true; handles.remove(this); if (users == 0) driver.releaseFence(nativeObject); } }
    }
    private Fence fence(GpuFence fence) {
        require(fence instanceof ComputeDevice.Fence f && !f.closed && handles.contains(fence), "Foreign or closed fence");
        return (Fence) fence;
    }
    private record FenceUse(Fence fence, long value) { FenceOp op() { return new FenceOp(fence.nativeObject, value); } }
    private static List<FenceOp> ops(List<FenceUse> uses) { return uses.stream().map(FenceUse::op).toList(); }
    @Override public GpuQueue queue() { check(); return queue(QueueKind.COMPUTE); }
    @Override public GpuQueue queue(QueueKind kind) {
        check();
        if (kind == QueueKind.COMPUTE) { if (computeQueue == null) computeQueue = new Queue(QueueKind.COMPUTE, 0, 0); return computeQueue; }
        if (transferQueue == null) { int hw = driver.transferQueue(); transferQueue = new Queue(QueueKind.TRANSFER, hw < 0 ? 0 : hw, 1); }
        return transferQueue;
    }
    /** A queue: its kind, the driver's hardware queue, its pending list, and its counters. */
    private final class Queue implements GpuQueue {
        final QueueKind kind; final int hardware, index;
        long submitted, completed, failed;
        Queue(QueueKind kind, int hardware, int index) { this.kind = kind; this.hardware = hardware; this.index = index; }
        @Override public QueueKind kind() { return kind; }
        @Override public boolean dedicated() { return kind == QueueKind.COMPUTE || hardware != 0; }
        @Override public GpuSubmission submit(GpuCommandEncoder encoder) { return ComputeDevice.this.submit(this, encoder); }
        @Override public GpuSubmission submit(GpuRecording recording) {
            if (kind != QueueKind.COMPUTE) throw new ComputeException(UNSUPPORTED, "Recordings run on the compute queue");
            return ComputeDevice.this.submit(recording);
        }
        @Override public QueueStats stats() {
            check(); progress();   // non-blocking: polls fences and command buffers, never waits
            var mine = queuesPending.get(index); long bytes = 0; for (var s : mine) bytes += s.transferBytes;
            return new QueueStats(mine.size(), submitted, completed, failed, bytes);
        }
    }

    private long nextResourceId;
    private final class Resource {
        final long id = ++nextResourceId;
        final Object nativeObject;
        final java.util.function.Consumer<Object> destroy;
        int references;
        int recorded;
        boolean mapped;
        String memoryClass; long bytes;   // buffers only
        boolean arena;                    // an arena's backing buffer: compute queue only
        Resource(Object nativeObject, java.util.function.Consumer<Object> destroy) {
            this.nativeObject = nativeObject; this.destroy = destroy; resources.add(this);
        }
        void retain() { references++; }
        void release() {
            if (--references == 0) {
                destroy.accept(nativeObject);
                resources.remove(this);
                if (memoryClass != null) {
                    var use = memoryClasses.get(memoryClass); use[0]--; use[1] -= bytes;
                    if (use[0] == 0) memoryClasses.remove(memoryClass);
                }
            }
        }
    }
    private final class Buffer implements BufferSlice {
        final Resource resource;
        final BufferDescriptor descriptor;
        final long offset, bytes;
        boolean released;
        Buffer(Resource resource, BufferDescriptor descriptor, long offset, long bytes) {
            this.resource = resource; this.descriptor = descriptor; this.offset = offset; this.bytes = bytes;
            resource.retain(); handles.add(this);
        }
        void valid() { check(); if (released) throw new ComputeException(CLOSED, "Buffer handle is closed"); }
        void usage(BufferUsage usage) { valid(); require(descriptor.usages().contains(usage), "Buffer requires " + usage); }
        Region region() { valid(); require(!resource.mapped, "Buffer is mapped; close mapping before recording GPU work"); return new Region(resource.nativeObject, offset, bytes); }
        @Override public long bytes() { return bytes; }
        @Override public long offset() { return offset; }
        @Override public GpuDevice device() { return ComputeDevice.this; }
        @Override public BufferDescriptor descriptor() { return descriptor; }
        @Override public boolean sharesStorageWith(GpuBuffer other) {
            return other instanceof ComputeDevice.Buffer buffer && resource == buffer.resource;
        }
        @Override public BufferSlice slice(long relativeOffset, long length) {
            valid(); range(relativeOffset, length, bytes); return new Buffer(resource, descriptor, Math.addExact(offset, relativeOffset), length);
        }
        @Override public GpuMapping map(Access access) {
            valid(); Objects.requireNonNull(access);
            require(bytes <= Integer.MAX_VALUE, "Mapped view exceeds Java ByteBuffer size; map a smaller slice");
            if (access != Access.WRITE) usage(BufferUsage.MAP_READ);
            if (access != Access.READ) usage(BufferUsage.MAP_WRITE);
            require(descriptor.placement() == Placement.SHARED, "Only shared storage can be mapped");
            progress(); require(resource.recorded == 0 && !resource.mapped, "Buffer has recorded/in-flight GPU work or an active mapping");
            ByteBuffer view = driver.map(resource.nativeObject, offset, bytes, access);
            if (access == Access.READ) view = view.asReadOnlyBuffer();
            final ByteBuffer mapped = view.order(java.nio.ByteOrder.nativeOrder());
            resource.mapped = true; resource.retain();
            GpuMapping mapping = new GpuMapping() {
                boolean done;
                @Override public ByteBuffer bytes() { check(); if (done) throw new ComputeException(CLOSED, "Mapping is closed"); return mapped; }
                @Override public void close() {
                    thread(); if (!done) {
                        done = true;
                        try { driver.unmap(resource.nativeObject, access); }
                        finally { resource.mapped = false; resource.release(); handles.remove(this); }
                    }
                }
            };
            handles.add(mapping); return mapping;
        }
        @Override public void close() { thread(); if (!released) { released = true; handles.remove(this); resource.release(); } }
    }
    private Buffer buffer(GpuBuffer buffer) {
        require(buffer instanceof ComputeDevice.Buffer && buffer.device() == this, "Cross-device or foreign buffer");
        Buffer b = (Buffer) buffer; b.valid(); return b;
    }
    private final class Pipeline implements GpuComputePipeline {
        final Resource resource;
        final PipelineDescriptor descriptor;
        boolean released;
        Pipeline(Resource resource, PipelineDescriptor descriptor) { this.resource = resource; this.descriptor = descriptor; resource.retain(); handles.add(this); }
        @Override public GpuDevice device() { return ComputeDevice.this; }
        @Override public PipelineDescriptor descriptor() { return descriptor; }
        private PipelineLimits limits;
        @Override public PipelineLimits limits() {
            check(); if (released) throw new ComputeException(CLOSED, "Pipeline is closed");
            if (limits == null) limits = driver.pipelineLimits(resource.nativeObject, descriptor, capabilities());
            return limits;
        }
        @Override public void close() { thread(); if (!released) { released = true; handles.remove(this); resource.release(); } }
    }
    private record ErrorCheck(GpuReadback readback, int offset, long expectedBytes) {
        byte[] snapshot() {
            byte[] bytes = readback.bytes();
            if (bytes.length != expectedBytes)
                throw new ComputeException(NATIVE_ERROR, "Kernel error readback returned " + bytes.length
                        + " bytes, expected " + expectedBytes);
            return bytes;
        }
    }
    private record CheckedDispatch(int command, GpuRecording.SubmissionCheck check) {}

    private final class Encoder implements GpuCommandEncoder {
        final List<Operation> commands = new ArrayList<>();
        /** The resources each command uses, parallel to {@code commands} (for recordings, which rebind). */
        final List<List<Resource>> commandResources = new ArrayList<>();
        final Set<Resource> used = Collections.newSetFromMap(new IdentityHashMap<>());
        final List<ErrorCheck> errorChecks = new ArrayList<>();
        final List<CheckedDispatch> recordingChecks = new ArrayList<>();
        private Buffer batchStorage;
        private GpuReadback batchReadback;
        private int nextSlot, batchStride, batchCapacity;
        boolean consumed, profile;
        String label = "", name = "";
        final List<FenceUse> waits = new ArrayList<>(), signals = new ArrayList<>();
        /** The effective label of each dispatch, in order. */
        final List<String> dispatchLabels = new ArrayList<>();
        Encoder() { handles.add(this); }
        private void errorBuffer(GpuBuffer errors) {
            require(errors != null && errors.bytes() >= KernelErrors.BYTES, "A kernel error buffer needs at least " + KernelErrors.BYTES + " bytes");
        }
        @Override public GpuCommandEncoder resetErrors(GpuBuffer errors) { errorBuffer(errors); return fill(errors, 0); }
        @Override public GpuCommandEncoder checkErrors(GpuBuffer errors) { errorBuffer(errors); errorChecks.add(new ErrorCheck(download(errors), 0, errors.bytes())); return this; }
        @Override public ErrorBatch batchErrors(int slots) {
            valid();
            require(batchStorage == null && slots > 0, "An encoder accepts one error batch with positive capacity");
            int alignment = limits().storageOffsetAlignment();
            // The storage offsets must also satisfy four-byte transfer alignment.
            long stride = ((KernelErrors.BYTES + (long) alignment - 1) / alignment) * alignment;
            while ((stride & 3) != 0) stride += alignment;
            require(stride <= Integer.MAX_VALUE / slots, "Error batch exceeds host readback size");
            long bytes = stride * slots;
            var desc = KernelErrors.descriptor();
            Buffer storage = (Buffer) allocate(new BufferDescriptor(bytes, desc.usages(), desc.placement(), "kernel-error-batch"));
            try {
                resetErrors(storage);
            } catch (RuntimeException ex) {
                storage.close();
                throw ex;
            }
            batchStorage = storage;
            batchStride = (int) stride;
            batchCapacity = slots;
            batchReadback = new GpuReadback();
            return this::nextErrorSlot;
        }
        private GpuBuffer nextErrorSlot(GpuCommandEncoder encoder) {
            valid();
            require(encoder == this, "The error batch belongs to a different encoder");
            require(nextSlot < batchCapacity, "Kernel error batch capacity exceeded");
            int offset = nextSlot * batchStride;
            var slice = batchStorage.slice(offset, KernelErrors.BYTES);
            errorChecks.add(new ErrorCheck(batchReadback, offset, batchStorage.bytes()));
            nextSlot++;
            return slice;
        }
        void valid() { check(); if (consumed) throw new ComputeException(CLOSED, "Encoder already submitted/closed"); }
        void retain(Resource r) { if (used.add(r)) { r.retain(); r.recorded++; } }
        void aligned(Buffer b) { require((b.offset & 3) == 0 && (b.bytes & 3) == 0, "Transfers require four-byte aligned ranges"); }
        @Override public GpuCommandEncoder upload(GpuBuffer destination, byte[] data) {
            valid(); Buffer b = buffer(destination); b.usage(BufferUsage.TRANSFER_DESTINATION); aligned(b);
            require(data.length == b.bytes, "Upload byte count must equal destination range");
            Region region = b.region(); byte[] snapshot = data.clone(); retain(b.resource); add(new Upload(region, snapshot), b.resource); return this;
        }
        @Override public GpuReadback download(GpuBuffer source) {
            return download(source, new GpuReadback());
        }
        GpuReadback download(GpuBuffer source, GpuReadback readback) {
            valid(); Buffer b = buffer(source); b.usage(BufferUsage.TRANSFER_SOURCE); aligned(b);
            require(b.bytes <= Integer.MAX_VALUE, "Host readback exceeds Java array size");
            Region region = b.region(); retain(b.resource); add(new Download(region, readback), b.resource); return readback;
        }
        @Override public GpuCommandEncoder copyToImage(GpuBuffer source, GpuImage destination, ImageRegion region) {
            return imageCopy(source, destination, region, true);
        }
        @Override public GpuCommandEncoder copyFromImage(GpuImage source, GpuBuffer destination, ImageRegion region) {
            return imageCopy(destination, source, region, false);
        }
        private GpuCommandEncoder imageCopy(GpuBuffer staging, GpuImage value, ImageRegion region, boolean upload) {
            valid();
            Buffer buffer = buffer(staging);
            Image image = image(value);
            buffer.usage(upload ? BufferUsage.TRANSFER_SOURCE : BufferUsage.TRANSFER_DESTINATION);
            require(image.descriptor.usages().contains(upload ? ImageDescriptor.Usage.TRANSFER_DESTINATION
                    : ImageDescriptor.Usage.TRANSFER_SOURCE), "Image missing transfer usage");
            region.validate(image.descriptor, buffer.offset, buffer.bytes);
            Region range = buffer.region();
            retain(buffer.resource);
            retain(image.resource);
            add(new ImageCopy(image.resource.nativeObject, image.descriptor, range, region, upload), buffer.resource, image.resource);
            return this;
        }
        @Override public GpuCommandEncoder copy(GpuBuffer source, GpuBuffer destination) {
            valid(); Buffer a = buffer(source), b = buffer(destination);
            a.usage(BufferUsage.TRANSFER_SOURCE); b.usage(BufferUsage.TRANSFER_DESTINATION); aligned(a); aligned(b);
            require(a.bytes == b.bytes, "Copy ranges must have equal byte sizes");
            require(!a.overlaps(b), "Overlapping device copy is unsupported");
            Region ar = a.region(), br = b.region(); retain(a.resource); retain(b.resource); add(new Copy(ar, br), a.resource, b.resource); return this;
        }
        @Override public GpuCommandEncoder fill(GpuBuffer destination, int pattern) {
            valid(); Buffer b = buffer(destination); b.usage(BufferUsage.TRANSFER_DESTINATION); aligned(b);
            Region region = b.region(); retain(b.resource); add(new Fill(region, pattern), b.resource); return this;
        }
        @Override public GpuCommandEncoder dispatch(GpuComputePipeline pipeline, Map<Integer, ? extends GpuBuffer> bindings, byte[] parameters, Dimensions groups) {
            return dispatch(pipeline, bindings, parameters, groups, "");
        }
        @Override public GpuCommandEncoder dispatch(GpuComputePipeline pipeline, Map<Integer, ? extends GpuBuffer> bindings,
                byte[] parameters, Dimensions groups, String label, GpuRecording.SubmissionCheck check) {
            Objects.requireNonNull(check, "submission check");
            dispatch(pipeline, bindings, parameters, groups, label);
            recordingChecks.add(new CheckedDispatch(commands.size() - 1, check));
            return this;
        }
        @Override public GpuCommandEncoder dispatchIndirect(GpuComputePipeline pipeline, Map<Integer, ? extends GpuBuffer> bindings, byte[] parameters, GpuBuffer args, long offset) {
            valid();
            if (!driver.indirectDispatch()) throw new ComputeException(UNSUPPORTED, "Indirect dispatch is not supported by this backend");
            Buffer a = buffer(args); a.usage(BufferUsage.INDIRECT);
            require(offset >= 0 && (offset & 3) == 0 && offset <= a.bytes - 12 && a.bytes >= 12, "Indirect arguments need 12 bytes at a 4-aligned offset inside the buffer");
            indirectArgs = a; indirectOffset = offset;
            try { return dispatch(pipeline, bindings, parameters, new Dimensions(1, 1, 1), ""); } finally { indirectArgs = null; }
        }
        private Buffer indirectArgs; private long indirectOffset;
        @Override public GpuCommandEncoder dispatch(GpuComputePipeline pipeline, Map<Integer, ? extends GpuBuffer> bindings, byte[] parameters, Dimensions groups, String dispatchLabel) {
            valid(); require(pipeline instanceof ComputeDevice.Pipeline && pipeline.device() == ComputeDevice.this, "Cross-device or foreign pipeline");
            Pipeline p = (Pipeline) pipeline;
            if (p.released) throw new ComputeException(CLOSED, "Pipeline handle is closed");
            var d = p.descriptor; limits().validateGroups(d.localSize(), groups);
            require(parameters.length == d.layout().parameterBytes(), "Scalar parameter byte count differs from layout");
            require(bindings.size() == d.layout().buffers().size(), "Binding count differs from layout");
            List<Bound> bound = new ArrayList<>(); List<Buffer> buffers = new ArrayList<>();
            for (var spec : d.layout().buffers()) {
                require(bindings.containsKey(spec.slot()), "Missing buffer slot " + spec.slot());
                Buffer b = buffer(bindings.get(spec.slot())); b.usage(BufferUsage.STORAGE);
                require(b.offset % limits().storageOffsetAlignment() == 0, "Misaligned storage binding at slot " + spec.slot());
                require(b.bytes >= spec.minimumBytes() && b.bytes <= limits().maxStorageRange(), "Invalid storage range at slot " + spec.slot());
                bound.add(new Bound(spec.slot(), b.region(), spec.access())); buffers.add(b);
            }
            for (int i = 0; i < buffers.size(); i++) for (int j = i + 1; j < buffers.size(); j++)
                require(!buffers.get(i).overlaps(buffers.get(j)) || (!bound.get(i).access().writes() && !bound.get(j).access().writes()), "Writable dispatch bindings overlap");
            Region indirect = null; Buffer args = indirectArgs;
            if (args != null) {
                for (int i = 0; i < buffers.size(); i++) {
                    var b = buffers.get(i);
                    require(!(bound.get(i).access().writes() && b.resource == args.resource && b.offset < args.offset + indirectOffset + 12
                            && args.offset + indirectOffset < b.offset + b.bytes), "The dispatch writes its own indirect arguments");
                }
                var whole = args.region(); indirect = new Region(whole.allocation(), whole.offset() + indirectOffset, 12);
            }
            byte[] snapshot = parameters.clone(); retain(p.resource); buffers.forEach(b -> retain(b.resource));
            if (args != null) retain(args.resource);
            List<Resource> rs = new ArrayList<>(); rs.add(p.resource); buffers.forEach(b -> rs.add(b.resource)); if (args != null) rs.add(args.resource);
            String inner = dispatchLabel == null ? "" : dispatchLabel;
            String effective = label.isEmpty() ? inner : inner.isEmpty() ? label : label + "/" + inner;
            commands.add(new Dispatch(p.resource.nativeObject, d, List.copyOf(bound), snapshot, groups, effective, indirect)); commandResources.add(rs);
            dispatchLabels.add(effective);
            return this;
        }
        void add(Operation c, Resource... rs) { commands.add(c); commandResources.add(List.of(rs)); }
        @Override public GpuCommandEncoder profile() { valid(); profile = true; return this; }
        @Override public GpuCommandEncoder label(String label) { valid(); this.label = label == null ? "" : label; return this; }
        @Override public GpuCommandEncoder name(String name) { valid(); this.name = name == null ? "" : name; return this; }
        @Override public GpuCommandEncoder waitFor(GpuFence f, long value) { valid(); waits.add(new FenceUse(fence(f), value)); return this; }
        @Override public GpuCommandEncoder signal(GpuFence f, long value) { valid(); signals.add(new FenceUse(fence(f), value)); return this; }
        void release() {
            if (batchStorage != null) batchStorage.close();
            for (var r : used) { r.recorded--; r.release(); }
            used.clear();
        }
        @Override public GpuRecording record() {
            valid();
            require(batchStorage == null && errorChecks.isEmpty(), "A recording cannot check kernel errors (readbacks are single-use)");
            require(commands.stream().noneMatch(c -> c instanceof Download), "A recording cannot contain downloads (readbacks are single-use)");
            consumed = true; handles.remove(this);
            for (var r : used) r.recorded--; // held, not in use, until a run is submitted
            return new Recording(this);
        }
        @Override public void close() {
            thread(); if (!consumed) {
                consumed = true; handles.remove(this); release();
                var error = new ComputeException(CLOSED, "Encoder closed without submission");
                for (var c : commands) if (c instanceof Download d) d.result().fail(error);
                commands.clear();
            }
        }
    }
    private GpuSubmission submit(Queue q, GpuCommandEncoder encoder) {
        check(); progress(); if (queueFailure != null) throw queueFailure;
        require(encoder instanceof ComputeDevice.Encoder && handles.contains(encoder), "Foreign or consumed encoder");
        Encoder e = (Encoder) encoder; e.valid();
        if (q.kind == QueueKind.TRANSFER) {
            require(q.hardware == 0 || e.commands.stream().noneMatch(c -> c instanceof ImageCopy),
                    "Images use the allocating device's compute queue family");
            require(e.commands.stream().noneMatch(c -> c instanceof Dispatch), "The transfer queue runs transfers and fills, not dispatches");
            require(e.used.stream().noneMatch(r -> r.arena), "Arena buffers are reused in queue order and run on the compute queue only");
        }
        Job job;
        var fences = new ArrayList<Fence>(); e.waits.forEach(u -> fences.add(u.fence())); e.signals.forEach(u -> fences.add(u.fence()));
        try {
            if (e.batchStorage != null) e.download(e.batchStorage, e.batchReadback);
            job = driver.submitOperations(q.hardware, List.copyOf(e.commands), e.profile, ops(e.waits), ops(e.signals));
        }
        catch (RuntimeException ex) {
            var reads = e.commands.stream().filter(c -> c instanceof Download).map(c -> ((Download) c).result()).toList();
            e.close();
            if (ex instanceof ComputeException error) {
                reads.forEach(read -> read.fail(error));
                if (error.code() == DEVICE_LOST) queueFailure = error;
            }
            throw ex;
        }
        e.consumed = true; handles.remove(e);
        fences.forEach(Fence::retain);
        Submission submission = new Submission(e.errorChecks, e.batchReadback, e.commands, () -> { e.release(); e.commands.clear(); fences.forEach(Fence::release); }, job);
        submission.name = e.name; submission.labels = List.copyOf(e.dispatchLabels); submission.transferBytes = transferBytes(e.commands);
        submission.queue = q; q.submitted++; queuesPending.get(q.index).add(submission); return submission;
    }
    private final class Submission implements GpuSubmission {
        final List<ErrorCheck> errorChecks;
        final GpuReadback batchReadback;
        final List<Operation> commands;
        final Runnable done;
        final Job job;
        String name = "";
        List<String> labels = List.of();
        long transferBytes;
        Queue queue;
        Status state = Status.PENDING;
        ComputeException error;
        java.util.OptionalLong gpuNanos = java.util.OptionalLong.empty();
        List<Duration> dispatchTimes = List.of();
        Submission(List<ErrorCheck> errorChecks, GpuReadback batchReadback, List<Operation> commands, Runnable done, Job job) {
            this.errorChecks = errorChecks; this.batchReadback = batchReadback; this.commands = commands; this.done = done; this.job = job;
        }
        void poll() {
            try {
                var result = job.poll();
                if (result == Status.PENDING) return;
                if (result == Status.FAILED) throw new ComputeException(NATIVE_ERROR, "Backend reported failed submission without diagnostics");
                if (queueFailure != null) throw queueFailure;
                state = Status.COMPLETE;
                gpuNanos = job.gpuNanos();
                long[] times = job.dispatchNanos();
                if (times != null) dispatchTimes = Arrays.stream(times).mapToObj(Duration::ofNanos).toList();
                // Data-dependent kernel errors fail this submission only: the queue stays usable and the other
                // readbacks keep their results for inspection.
                byte[] batchBytes = null;
                for (var check : errorChecks) {
                    byte[] bytes;
                    if (check.readback() == batchReadback) {
                        if (batchBytes == null) batchBytes = check.snapshot();
                        bytes = batchBytes;
                    } else {
                        bytes = check.snapshot();
                    }
                    var report = KernelErrors.parse(bytes, check.offset());
                    if (report.any()) {
                        state = Status.FAILED;
                        error = new ComputeException(KERNEL_ERROR, "Kernel reported errors: " + report);
                        break;
                    }
                }
            } catch (ComputeException ex) {
                state = Status.FAILED; error = ex; queueFailure = ex;
                for (var c : commands) if (c instanceof Download d) d.result().fail(ex);
            }
            if (queue != null) { if (state == Status.COMPLETE) queue.completed++; else queue.failed++; }
            try { job.close(); } finally { done.run(); }
        }
        @Override public Status status() { thread(); if (state == Status.PENDING) progress(); return state; }
        @Override public Optional<ComputeException> failure() { status(); return Optional.ofNullable(error); }
        @Override public List<Duration> dispatchTimes() { status(); return dispatchTimes; }
        @Override public List<DispatchTiming> dispatchTimings() {
            status(); List<DispatchTiming> out = new ArrayList<>();
            for (int i = 0; i < dispatchTimes.size(); i++) out.add(new DispatchTiming(i, i < labels.size() ? labels.get(i) : "", dispatchTimes.get(i)));
            return out;
        }
        @Override public String name() { return name; }
        @Override public Optional<Duration> gpuTime() {
            status(); return gpuNanos.isPresent() ? Optional.of(Duration.ofNanos(gpuNanos.getAsLong())) : Optional.empty();
        }
        @Override public boolean await(Duration timeout) {
            thread(); if (timeout.isNegative()) throw new IllegalArgumentException("Negative timeout");
            long budget; try { budget = timeout.toNanos(); } catch (ArithmeticException ex) { budget = Long.MAX_VALUE; }
            long start = System.nanoTime();
            while (status() == Status.PENDING) {
                long left = budget - (System.nanoTime() - start);
                if (left <= 0) return false;
                // block on the driver's completion signal (a fence, a command-buffer handler), in slices so that
                // interrupts and earlier submissions are noticed; drivers without one sleep briefly
                job.await(Math.min(left, 10_000_000L));
                if (Thread.currentThread().isInterrupted()) throw new ComputeException(TIMEOUT, "Interrupted while waiting; submission remains owned by device");
            }
            if (error != null) throw error; return true;
        }
        /** Waits for completion. A failed submission's error is reported by await, status and failure(), not again here. */
        @Override public void close() {
            boolean done;
            try { done = await(Duration.ofSeconds(30)); }
            catch (ComputeException e) { if (e != error) throw e; done = true; }
            if (!done) throw new ComputeException(TIMEOUT, "Submission still pending after 30 seconds; device retains its resources");
        }
    }
    private final class Recording implements GpuRecording {
        final List<Operation> commands;
        final List<List<Resource>> commandResources;
        /** How many commands use each resource; each resource is retained once while counted. */
        final Map<Resource, Integer> counts = new IdentityHashMap<>();
        final int[] dispatchIndex;
        final Prepared prepared;
        Submission running;
        boolean closed;
        final String name;
        final List<String> labels;
        Object tag;
        List<FenceUse> waits, signals;
        Recording(Encoder e) {
            name = e.name; labels = List.copyOf(e.dispatchLabels); waits = List.copyOf(e.waits); signals = List.copyOf(e.signals);
            commands = new ArrayList<>(e.commands); commandResources = new ArrayList<>(e.commandResources);
            for (var rs : commandResources) for (var r : rs) counts.merge(r, 1, Integer::sum);
            for (var r : e.used) if (!counts.containsKey(r)) r.release(); // never the case; keeps the books exact
            dispatchIndex = java.util.stream.IntStream.range(0, commands.size()).filter(i -> commands.get(i) instanceof Dispatch).toArray();
            for (var check : e.recordingChecks) addCheck(check.command(), check.check());
            Prepared p;
            try { p = driver.prepareOperations(List.copyOf(commands), e.profile); }
            catch (RuntimeException ex) { counts.keySet().forEach(Resource::release); throw ex; }
            prepared = p; handles.add(this);
        }
        void valid() {
            check();
            if (closed) throw new ComputeException(CLOSED, "Recording is closed");
            require(!checking, "Cannot change or resubmit a recording during a submission check");
        }
        /** Waits for the run in flight, so the recording can change. */
        void idle() {
            if (running != null && running.state == GpuSubmission.Status.PENDING && !running.await(Duration.ofSeconds(30)))
                throw new ComputeException(TIMEOUT, "Recording still running after 30 seconds");
        }
        int index(int dispatch) {
            require(dispatch >= 0 && dispatch < dispatchIndex.length, "No dispatch " + dispatch + " in a recording of " + dispatchIndex.length);
            return dispatchIndex[dispatch];
        }
        @Override public int dispatches() { return dispatchIndex.length; }
        @Override public String name() { return name; }
        @Override public Object tag() { return tag; }
        @Override public GpuRecording tag(Object tag) { valid(); this.tag = tag; return this; }
        @Override public GpuRecording waitFor(GpuFence f, long value) { valid(); waits = f == null ? List.of() : List.of(new FenceUse(fence(f), value)); return this; }
        @Override public GpuRecording signal(GpuFence f, long value) { valid(); signals = f == null ? List.of() : List.of(new FenceUse(fence(f), value)); return this; }
        // Allocate snapshots lazily. An unedited recording has no per-dispatch validation work on submit.
        final Map<Integer, ReplayBounds.Arguments> original = new HashMap<>();
        final java.util.BitSet edited = new java.util.BitSet();

        ReplayBounds.Arguments arguments(int i) {
            Dispatch d = (Dispatch) commands.get(i);
            var regions = new HashMap<Integer, ReplayBounds.Region>();
            for (int k = 0; k < d.bindings().size(); k++) {
                Bound b = d.bindings().get(k);
                regions.put(b.slot(), new ReplayBounds.Region(commandResources.get(i).get(k + 1).id,
                        b.region().offset(), b.region().bytes()));
            }
            return new ReplayBounds.Arguments(d.parameters(), d.groups(), regions, d.indirect() != null);
        }

        private final List<Guard> guards = new ArrayList<>();
        private boolean checking;

        private final class Guard {
            final int index;
            final SubmissionCheck check;
            final ReplayBounds.Arguments captured;
            Operation last;
            ReplayBounds.Arguments current;

            Guard(int index, SubmissionCheck check) {
                this.index = index;
                this.check = check;
                last = commands.get(index);
                current = arguments(index);
                captured = original.getOrDefault(index, current);
            }

            boolean accepts() {
                var command = commands.get(index);
                if (command != last) {
                    current = arguments(index);
                    last = command;
                }
                return check.valid(captured, current);
            }
        }

        void addCheck(int index, SubmissionCheck check) {
            guards.add(new Guard(index, Objects.requireNonNull(check, "submission check")));
        }

        @Override public GpuRecording checkOnSubmit(int dispatch, SubmissionCheck check) {
            valid();
            addCheck(index(dispatch), check);
            return this;
        }

        void validateChecks() {
            if (guards.isEmpty()) return;
            checking = true;
            try {
                for (int i = 0; i < guards.size(); i++) {
                    var guard = guards.get(i);
                    boolean accepted;
                    try {
                        accepted = guard.accepts();
                    } catch (RuntimeException ex) {
                        throw new ComputeException(STALE_RECORDING, "Submission check failed for command " + guard.index, ex);
                    }
                    if (!accepted) throw new ComputeException(STALE_RECORDING, "Submission check rejected command " + guard.index);
                }
            } finally {
                checking = false;
            }
        }

        void beforeEdit(int i) {
            original.computeIfAbsent(i, this::arguments);
            edited.set(i);
        }

        void validateEdits() {
            for (int i = edited.nextSetBit(0); i >= 0; i = edited.nextSetBit(i + 1)) {
                var d = (Dispatch) commands.get(i);
                d.descriptor().replayBounds().check(d.descriptor().entryPoint(), original.get(i), arguments(i));
            }
            edited.clear();
        }
        @Override public GpuRecording parameters(int dispatch, byte[] parameters) {
            valid(); int i = index(dispatch); var d = (Dispatch) commands.get(i);
            require(parameters.length == d.descriptor().layout().parameterBytes(), "Scalar parameter byte count differs from layout");
            if (java.util.Arrays.equals(d.parameters(), parameters)) return this;
            idle(); beforeEdit(i); commands.set(i, d.withParameters(parameters.clone())); return this;
        }
        @Override public GpuRecording groups(int dispatch, Dimensions groups) {
            valid(); int i = index(dispatch); var d = (Dispatch) commands.get(i);
            require(d.indirect() == null, "Dispatch " + dispatch + " is indirect: its group counts come from its argument buffer");
            limits().validateGroups(d.descriptor().localSize(), groups);
            if (d.groups().equals(groups)) return this;
            idle(); beforeEdit(i); commands.set(i, d.withGroups(groups)); return this;
        }
        @Override public GpuRecording bind(int dispatch, int slot, GpuBuffer buffer) {
            valid(); int i = index(dispatch); var d = (Dispatch) commands.get(i);
            int position = -1;
            for (int k = 0; k < d.bindings().size(); k++) if (d.bindings().get(k).slot() == slot) position = k;
            require(position >= 0, "Dispatch " + dispatch + " has no buffer slot " + slot);
            var spec = d.descriptor().layout().buffers().stream().filter(x -> x.slot() == slot).findFirst().orElseThrow();
            Buffer b = buffer(buffer); b.usage(BufferUsage.STORAGE);
            require(b.offset % limits().storageOffsetAlignment() == 0, "Misaligned storage binding at slot " + slot);
            require(b.bytes >= spec.minimumBytes() && b.bytes <= limits().maxStorageRange(), "Invalid storage range at slot " + slot);
            Region region = b.region();
            // the dispatch's other bindings: writable overlaps are rejected as when recording
            List<Resource> rs = commandResources.get(i);
            for (int k = 0; k < d.bindings().size(); k++) {
                if (k == position) continue;
                var other = d.bindings().get(k).region();
                boolean overlaps = rs.get(k + 1) == b.resource && b.offset < other.offset() + other.bytes() && other.offset() < b.offset + b.bytes;
                require(!overlaps || (!spec.access().writes() && !d.bindings().get(k).access().writes()), "Writable dispatch bindings overlap");
            }
            if (d.indirect() != null && spec.access().writes() && rs.getLast() == b.resource) {
                var args = d.indirect();
                require(b.offset >= args.offset() + 12 || args.offset() >= b.offset + b.bytes,
                        "The dispatch writes its own indirect arguments");
            }
            if (rs.get(position + 1) == b.resource && d.bindings().get(position).region().equals(region)) return this;
            idle(); beforeEdit(i);
            var bound = new ArrayList<>(d.bindings()); bound.set(position, new Bound(slot, region, spec.access()));
            commands.set(i, d.withBindings(List.copyOf(bound)));
            var newRs = new ArrayList<>(rs); Resource old = newRs.set(position + 1, b.resource); commandResources.set(i, newRs);
            if (counts.merge(b.resource, 1, Integer::sum) == 1) b.resource.retain();
            if (counts.merge(old, -1, Integer::sum) == 0) { counts.remove(old); old.release(); }
            return this;
        }
        @Override public void close() {
            thread(); if (closed) return;
            valid(); idle(); closed = true; guards.clear(); handles.remove(this);
            try { prepared.close(); } finally { counts.keySet().forEach(Resource::release); counts.clear(); }
        }
    }
    private GpuSubmission submit(GpuRecording recording) {
        check(); progress(); if (queueFailure != null) throw queueFailure;
        require(recording instanceof ComputeDevice.Recording r0 && handles.contains(recording), "Foreign or closed recording");
        Recording r = (Recording) recording; r.valid(); r.idle(); r.validateChecks(); r.validateEdits();
        var inUse = List.copyOf(r.counts.keySet());
        for (var res : inUse) require(!res.mapped, "A buffer of the recording is mapped; close the mapping before submitting");
        for (var res : inUse) res.recorded++;
        Job job;
        var fences = new ArrayList<Fence>(); r.waits.forEach(u -> fences.add(u.fence())); r.signals.forEach(u -> fences.add(u.fence()));
        try { job = driver.submitOperations(r.prepared, List.copyOf(r.commands), ops(r.waits), ops(r.signals)); }
        catch (RuntimeException ex) {
            for (var res : inUse) res.recorded--;
            if (ex instanceof ComputeException error && error.code() == DEVICE_LOST) queueFailure = error;
            throw ex;
        }
        fences.forEach(Fence::retain);
        Submission submission = new Submission(List.of(), null, List.of(), () -> { for (var res : inUse) res.recorded--; fences.forEach(Fence::release); }, job);
        submission.name = r.name; submission.labels = r.labels; submission.transferBytes = transferBytes(r.commands);
        var q = (Queue) queue(QueueKind.COMPUTE);
        submission.queue = q; q.submitted++; r.running = submission; queuesPending.get(0).add(submission); return submission;
    }
    private static long transferBytes(List<Operation> commands) {
        long bytes = 0;
        for (var c : commands) {
            if (c instanceof Upload u) bytes += u.data().length;
            else if (c instanceof Download d) bytes += d.source().bytes();
        }
        return bytes;
    }
    private void progress() {
        for (var queuePending : queuesPending) {
            while (!queuePending.isEmpty()) {
                Submission s = queuePending.getFirst(); s.poll();
                if (s.state == GpuSubmission.Status.PENDING) break;
                queuePending.removeFirst();
            }
        }
    }
    @Override public void close() {
        thread(); if (closed) return;
        ComputeException failure = queueFailure;
        List<Submission> all = new ArrayList<>(); queuesPending.forEach(all::addAll);
        for (var s : all) {
            try { if (!s.await(Duration.ofSeconds(30))) throw new ComputeException(TIMEOUT, "Device drain timed out; retry close after completion"); }
            catch (ComputeException ex) { if (s.state == GpuSubmission.Status.PENDING) throw ex; failure = ex; }
        }
        // Mappings, handles, and encoders each own independent references; order does not matter.
        for (var handle : List.copyOf(handles)) {
            try { handle.close(); } catch (RuntimeException ex) { throw ex; } catch (Exception ex) { throw new AssertionError(ex); }
        }
        if (!resources.isEmpty()) throw new IllegalStateException("Unreleased compute resources: " + resources.size());
        closed = true; driver.close(); if (failure != null) throw failure;
    }
}
