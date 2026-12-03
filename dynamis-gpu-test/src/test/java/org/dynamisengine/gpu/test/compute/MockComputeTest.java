package org.dynamisengine.gpu.test.compute;
import org.dynamisengine.gpu.api.compute.*;
import org.junit.jupiter.api.Test;
import java.time.Duration;
import java.util.*;
import static org.junit.jupiter.api.Assertions.*;
class MockComputeTest extends CapabilityTierConformance {
    @Override protected GpuProvider provider() { return new MockComputeProvider(); }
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
