package org.dynamisengine.gpu.test.compute;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.ReplayBounds;
import org.dynamisengine.gpu.api.compute.kit.KernelVariants;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import java.time.Duration;
import java.util.*;
import static org.junit.jupiter.api.Assertions.*;
class MockComputeTest extends CapabilityTierConformance {
    @Override protected GpuProvider provider() { return new MockComputeProvider(); }
    @Test void opaqueReplayEditsAreRejectedBeforeTheDriverReceivesThem() {
        // The mock has no native memory access. Every edited grid and count is small.
        var descriptor = new PipelineDescriptor(kernel(), "vector_add", new BindingLayout(List.of(
                new BindingLayout.BufferBinding(0, Access.READ, 4), new BindingLayout.BufferBinding(1, Access.READ, 4),
                new BindingLayout.BufferBinding(2, Access.WRITE, 4)), 4), new Dimensions(64, 1, 1), Map.of(), Set.of("FP32"), Set.of());
        try (var a = buffer(32, Placement.PRIVATE); var b = buffer(32, Placement.PRIVATE);
             var c = buffer(32, Placement.PRIVATE); var p = device.pipeline(descriptor); var e = device.encoder()) {
            e.dispatch(p, Map.of(0, a, 1, b, 2, c), scalar(8), new Dimensions(1, 1, 1));
            try (var recording = e.record()) {
                var random = new SplittableRandom(17);
                var baseline = device.queue().stats();
                for (int i = 0; i < 60; i++) {
                    recording.parameters(0, scalar(9 + random.nextInt(20)));
                    assertEquals(ComputeException.Code.INVALID_ARGUMENT,
                            assertThrows(ComputeException.class, () -> device.queue().submit(recording)).code());
                }
                recording.parameters(0, scalar(8)).groups(0, new Dimensions(2, 1, 1));
                assertThrows(ComputeException.class, () -> device.queue().submit(recording));
                assertEquals(baseline, device.queue().stats());
                recording.groups(0, new Dimensions(1, 1, 1));
                await(device.queue().submit(recording));
            }
        }
    }

    @Test void replayChecksTheFinalTupleOnceAndOnlyBeforeSubmission() {
        var calls = new AtomicInteger();
        var layout = new BindingLayout(List.of(new BindingLayout.BufferBinding(0, Access.READ, 4),
                new BindingLayout.BufferBinding(1, Access.READ, 4), new BindingLayout.BufferBinding(2, Access.WRITE, 4)), 8);
        var bounds = ReplayBounds.of(Set.of(0), (before, after) -> {
            calls.incrementAndGet();
            long count = after.u32(0);
            ReplayBounds.require(count == after.groups().x() * 4L, "grid does not match count");
            for (int slot = 0; slot < 3; slot++)
                ReplayBounds.require(after.binding(slot).bytes() >= count * 4, "short vector");
        });
        var descriptor = new PipelineDescriptor(kernel(), "vector_add", layout, new Dimensions(64, 1, 1),
                Map.of(), Set.of("FP32"), Set.of(), bounds);
        var block = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putInt(0, 4);
        try (var a = buffer(32, Placement.PRIVATE); var b = buffer(32, Placement.PRIVATE);
             var c = buffer(16, Placement.PRIVATE); var large = buffer(32, Placement.PRIVATE);
             var pipeline = device.pipeline(descriptor); var encoder = device.encoder()) {
            encoder.dispatch(pipeline, Map.of(0, a, 1, b, 2, c), block.array(), new Dimensions(1, 1, 1));
            try (var recording = encoder.record()) {
                await(device.queue().submit(recording));
                recording.parameters(0, block.putInt(4, 19).array());
                await(device.queue().submit(recording));
                assertEquals(0, calls.get(), "the second word is a non-shape scalar");

                recording.groups(0, new Dimensions(2, 1, 1)).parameters(0, block.putInt(0, 8).array());
                var before = device.queue().stats();
                assertThrows(ComputeException.class, () -> device.queue().submit(recording));
                assertEquals(before, device.queue().stats());
                recording.bind(0, 2, large);
                await(device.queue().submit(recording));
                assertEquals(2, calls.get(), "the repaired tuple is validated on retry");
                await(device.queue().submit(recording));
                assertEquals(2, calls.get());
            }
        }
    }

    @Test void stagingUsesThePreferredCompiledPipelineThatFitsAndReleasesEachRejectedOne() {
        var driver = new MockComputeProvider.MockDriver();
        var layout = new BindingLayout(List.of(), 0);
        var fast = new PipelineDescriptor(new KernelBundle("fast", "1", kernel().executables()), "vector_add", layout,
                new Dimensions(64, 1, 1), Map.of(), Set.of(), Set.of());
        var compact = new PipelineDescriptor(new KernelBundle("compact", "1", kernel().executables()), "vector_add",
                layout, fast.localSize(), Map.of(), Set.of(), Set.of());
        var variants = KernelVariants.staging(fast, compact);
        try (var dev = new MockComputeProvider(driver).adapters().getFirst().open()) {
            long max = dev.capabilities().maxGroupSharedBytes();
            var fits = new PipelineLimits(256, 32, max, PipelineLimits.SharedMemorySource.COMPILED_PIPELINE);
            driver.compiledLimits.put("compact", fits);
            driver.compiledLimits.put("fast", fits);
            try (var selected = variants.compile(dev)) { assertSame(fast, selected.descriptor()); }
            assertEquals(1, driver.pipelinesReleased);
            driver.compiledLimits.put("fast", new PipelineLimits(256, 32, max + 16, fits.sharedMemorySource()));
            try (var selected = variants.compile(dev)) { assertSame(compact, selected.descriptor()); }
            assertEquals(3, driver.pipelinesReleased);
            driver.compiledLimits.put("compact", new PipelineLimits(256, 32, -1, PipelineLimits.SharedMemorySource.UNKNOWN));
            assertEquals(ComputeException.Code.UNSUPPORTED, assertThrows(ComputeException.class, () -> variants.compile(dev)).code());
            assertEquals(5, driver.pipelinesReleased);
        }
    }

    @Test void pipelinesOverTheGroupSharedMemoryLimitFailAtCreation() {
        var driver = new MockComputeProvider.MockDriver();
        var layout = new BindingLayout(List.of(), 0);
        var descriptor = new PipelineDescriptor(new KernelBundle("big", "1", kernel().executables()), "vector_add", layout,
                new Dimensions(64, 1, 1), Map.of(), Set.of(), Set.of());
        try (var dev = new MockComputeProvider(driver).adapters().getFirst().open()) {
            long max = dev.capabilities().maxGroupSharedBytes();
            driver.compiledLimits.put("big", new PipelineLimits(256, 32, max + 1, PipelineLimits.SharedMemorySource.COMPILED_PIPELINE));
            var over = assertThrows(ComputeException.class, () -> dev.pipeline(descriptor));
            assertEquals(ComputeException.Code.RESOURCE_EXHAUSTED, over.code());
            assertTrue(over.getMessage().contains(String.valueOf(max + 1)), over.getMessage());
            assertEquals(1, driver.pipelinesReleased, "the over-budget native pipeline is released");
            driver.compiledLimits.put("big", new PipelineLimits(256, 32, max, PipelineLimits.SharedMemorySource.COMPILED_PIPELINE));
            try (var fits = dev.pipeline(descriptor)) { assertEquals(max, fits.limits().groupSharedBytes()); }
            driver.compiledLimits.put("big", new PipelineLimits(256, 32, -1, PipelineLimits.SharedMemorySource.UNKNOWN));
            try (var unknown = dev.pipeline(descriptor)) { assertEquals(-1, unknown.limits().groupSharedBytes()); }
        }
    }

    @Test void stagingRecordsEverySubstitution() {
        var driver = new MockComputeProvider.MockDriver();
        var layout = new BindingLayout(List.of(), 0);
        var big = new PipelineDescriptor(new KernelBundle("staged-big", "1", kernel().executables()), "vector_add", layout,
                new Dimensions(64, 1, 1), Map.of(), Set.of(), Set.of());
        var small = new PipelineDescriptor(new KernelBundle("staged-small", "1", kernel().executables()), "vector_add", layout,
                new Dimensions(64, 1, 1), Map.of(), Set.of(), Set.of());
        try (var dev = new MockComputeProvider(driver).adapters().getFirst().open()) {
            long max = dev.capabilities().maxGroupSharedBytes();
            driver.compiledLimits.put("staged-big", new PipelineLimits(256, 32, max + 1, PipelineLimits.SharedMemorySource.COMPILED_PIPELINE));
            driver.compiledLimits.put("staged-small", new PipelineLimits(256, 32, max / 2, PipelineLimits.SharedMemorySource.COMPILED_PIPELINE));
            try (var chosen = org.dynamisengine.gpu.api.compute.kit.KernelVariants.staging(big, small).compile(dev)) {
                assertEquals("staged-small", chosen.descriptor().kernel().name());
            }
            var events = org.dynamisengine.gpu.api.compute.kit.KernelVariants.creationFallbacks(dev);
            assertEquals(1, events.size(), events.toString());
            assertEquals("staged-big", events.getFirst().preferred());
            assertEquals("staged-small", events.getFirst().selected());
            assertTrue(events.getFirst().reason().contains(String.valueOf(max + 1)), events.getFirst().reason());
        }
    }

    @Test void externalDrawAndPendingSubmissionReleaseEachOwnerExactlyOnce() {
        var driver = new MockComputeProvider.MockDriver();
        try (var local = new MockComputeProvider(driver).adapters().getFirst().open()) {
            var d = new ImageDescriptor(ImageDescriptor.Shape.D2, 4, 4, 1, ImageDescriptor.Format.R32_FLOAT,
                    Set.of(ImageDescriptor.Usage.TRANSFER_DESTINATION));
            var draw = new GpuResourceLease();
            try (var image = local.createImage(d); var sampler = local.createSampler(SamplerDescriptor.linearClamp());
                 var e = local.encoder()) {
                draw.retain(image);
                draw.retain(sampler);
                GpuImages.upload(e, image, new byte[64]);
                try (var job = local.queue().submit(e)) {
                    sampler.close(); image.close();
                    assertEquals(0, driver.imagesReleased);
                    assertEquals(0, driver.samplersReleased);
                    draw.close(); draw.close();
                    assertEquals(1, driver.samplersReleased);
                    assertEquals(0, driver.imagesReleased);
                    assertTrue(job.await(WAIT));
                    assertEquals(1, driver.imagesReleased);
                }
            } finally { draw.close(); }
        }
        assertEquals(driver.allocated, driver.released);
    }
    /** The mock has no probe executable, so it reports no measured features. */
    @Override protected Boolean expectedFusedFma() { return false; }
    @Override protected KernelBundle kernel() { return new KernelBundle("vector-add", "1", Map.of(Backend.MOCK, new KernelBundle.Executable(KernelBundle.Format.MOCK, new byte[0]))); }
    @Test void pendingMappingAndEncoderCancellationReleaseStorage() {
        var driver = new MockComputeProvider.MockDriver(); driver.hold = true;
        try (var d = new MockComputeProvider(driver).adapters().getFirst().open()) {
            var b = d.allocate(new BufferDescriptor(256, EnumSet.allOf(BufferUsage.class), Placement.SHARED));
            var e = d.encoder(); var read = e.download(b); var s = d.queue().submit(e);
            assertThrows(ComputeException.class, () -> b.map(Access.READ)); b.close();
            assertEquals(0, driver.released); driver.hold = false; assertTrue(s.await(WAIT)); assertEquals(1, driver.released);
            var c = d.allocate(new BufferDescriptor(256, Set.of(BufferUsage.TRANSFER_SOURCE), Placement.SHARED));
            var abandoned = d.encoder(); var cancelled = abandoned.download(c); c.close(); abandoned.close();
            assertEquals(2, driver.released); assertEquals(ComputeException.Code.CLOSED, assertThrows(ComputeException.class, cancelled::bytes).code());
            assertEquals(256, read.bytes().length);
        }
    }
    @Test void shortErrorReadbackFailsAndReleasesPendingJobs() {
        for (boolean batched : List.of(false, true)) {
            var driver = new MockComputeProvider.MockDriver();
            driver.hold = true;
            var d = new MockComputeProvider(driver).adapters().getFirst().open();
            GpuReadback sibling;
            GpuSubmission first, pending;
            try (var e = d.encoder(); var errors = d.allocate(KernelErrors.descriptor());
                 var next = d.encoder()) {
                sibling = e.download(errors);
                if (batched) {
                    var batch = e.batchErrors(2);
                    batch.next(e).close();
                    batch.next(e).close();
                    driver.truncateDownloadOfSize = 2 * KernelErrors.BYTES;
                } else {
                    // A larger ordinary error buffer also requires the entire snapshot.
                    try (var full = d.allocate(new BufferDescriptor(32, KernelErrors.descriptor().usages(), Placement.PRIVATE))) {
                        e.resetErrors(full).checkErrors(full);
                    }
                    driver.truncateDownloadOfSize = 32;
                }
                first = d.queue().submit(e);
                pending = d.queue().submit(next);
            }
            driver.hold = false;
            var failure = assertThrows(ComputeException.class, () -> first.await(WAIT));
            assertEquals(ComputeException.Code.NATIVE_ERROR, failure.code());
            assertTrue(failure.getMessage().contains("31 bytes, expected 32"));
            assertSame(failure, assertThrows(ComputeException.class, sibling::bytes));
            assertSame(failure, assertThrows(ComputeException.class, () -> pending.await(WAIT)));
            assertEquals(GpuSubmission.Status.FAILED, first.status());
            assertEquals(2, driver.jobsClosed);
            assertEquals(driver.allocated, driver.released);
            assertSame(failure, assertThrows(ComputeException.class, d::close));
            d.close();
        }
    }
    @Test void interleavedErrorSnapshotsRetainRegistrationOrder() {
        try (var d = provider().adapters().getFirst().open(); var e = d.encoder();
             var ordinary = d.allocate(KernelErrors.descriptor())) {
            var batch = e.batchErrors(3);
            batch.next(e).close();
            e.resetErrors(ordinary).checkErrors(ordinary);
            try (var fails = batch.next(e)) { e.fill(fails, 3); }
            e.fill(ordinary, 9).checkErrors(ordinary);
            try (var later = batch.next(e)) { e.fill(later, 7); }
            var s = d.queue().submit(e);
            var failure = assertThrows(ComputeException.class, () -> s.await(WAIT));
            assertEquals(ComputeException.Code.KERNEL_ERROR, failure.code());
            assertTrue(failure.getMessage().contains("codes 0x00000003"));
            try (var good = d.encoder()) { assertTrue(d.queue().submit(good).await(WAIT)); }
        }
    }
    @Test void timeoutDeferredReleaseAndFailurePoisoning() {
        var driver = new MockComputeProvider.MockDriver(); driver.hold = true;
        var d = new MockComputeProvider(driver).adapters().getFirst().open();
        var b = d.allocate(new BufferDescriptor(256, Set.of(BufferUsage.TRANSFER_DESTINATION, BufferUsage.TRANSFER_SOURCE), Placement.PRIVATE));
        var e = d.encoder(); e.fill(b, 0); var out = e.download(b); var s = d.queue().submit(e); b.close();
        assertFalse(s.await(Duration.ZERO)); assertEquals(0, driver.released);
        assertThrows(ComputeException.class, out::bytes); driver.hold = false; assertTrue(s.await(WAIT)); assertEquals(1, driver.released);
        var c = d.allocate(new BufferDescriptor(256, Set.of(BufferUsage.TRANSFER_DESTINATION), Placement.SHARED));
        var f = d.encoder(); f.fill(c, 1); driver.nextFailure = new ComputeException(ComputeException.Code.DEVICE_LOST, "injected device loss");
        var failed = d.queue().submit(f); c.close();
        assertEquals(ComputeException.Code.DEVICE_LOST, assertThrows(ComputeException.class, () -> failed.await(WAIT)).code());
        assertEquals(2, driver.released); assertThrows(ComputeException.class, d::close); d.close();
    }
}
