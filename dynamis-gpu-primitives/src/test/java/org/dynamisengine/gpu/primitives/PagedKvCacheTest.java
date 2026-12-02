package org.dynamisengine.gpu.primitives;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.test.compute.MockComputeProvider;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;

import static org.junit.jupiter.api.Assertions.*;

class PagedKvCacheTest {
    @Test void copyOnWriteReleasesThePoolsWhenTheRecordedCopiesComplete() {
        var driver = new MockComputeProvider.MockDriver();
        var adapter = new MockComputeProvider(driver).adapters().getFirst();
        try (var device = new CopyOnlyDevice(adapter.open())) {
            exerciseFork(device);
            assertEquals(4, driver.allocated);
            assertEquals(driver.allocated, driver.released, "all cache pools must be released before device.close()");
        }
    }

    static void exerciseFork(GpuDevice device) {
        var config = new PagedKvCache.Config(2, 1, 2, 32, 2);
        long size = config.pageBytes();
        try (var encoder = device.encoder()) {
            var reads = new GpuReadback[config.layers() * 2];
            try (var cache = PagedKvCache.create(device, config); var parent = cache.newSequence()) {
                cache.reserve(encoder, parent, 1);
                for (int layer = 0; layer < config.layers(); layer++) {
                    for (int kind = 0; kind < 2; kind++) {
                        var pool = kind == 0 ? cache.keys(layer) : cache.values(layer);
                        encoder.fill(pool, 0);
                        try (var original = pool.slice(parent.pages()[0] * size, size)) {
                            encoder.fill(original, 1 + layer * 2 + kind);
                        }
                    }
                }
                try (var child = cache.fork(parent)) {
                    cache.reserve(encoder, child, 1);
                    assertNotEquals(parent.pages()[0], child.pages()[0]);
                    for (int i = 0; i < reads.length; i++) {
                        var pool = i % 2 == 0 ? cache.keys(i / 2) : cache.values(i / 2);
                        try (var copied = pool.slice(child.pages()[0] * size, size)) {
                            reads[i] = encoder.download(copied);
                        }
                    }
                }
            }
            for (int layer = 0; layer < config.layers(); layer++) {
                for (String prefix : new String[]{"kv-keys-", "kv-values-"}) {
                    assertEquals(new MemoryUse(1, config.poolBytes()), device.memoryByLabel().get(prefix + layer),
                            "the encoder still owns the recorded copies");
                }
            }
            try (var sub = device.queue().submit(encoder)) {
                assertTrue(sub.await(Duration.ofSeconds(30)));
            }
            for (int i = 0; i < reads.length; i++) {
                var ints = ByteBuffer.wrap(reads[i].bytes()).order(ByteOrder.nativeOrder()).asIntBuffer();
                while (ints.hasRemaining()) assertEquals(i + 1, ints.get());
            }
        }
    }

    /** The mock executes real fills, copies and downloads. reserve() does not dispatch the KV write pipeline. */
    private record CopyOnlyDevice(GpuDevice delegate) implements GpuDevice {
        @Override public GpuAdapter adapter() { return delegate.adapter(); }
        @Override public GpuBuffer allocate(BufferDescriptor d) { return delegate.allocate(d); }
        @Override public java.util.Map<String, MemoryUse> memoryByLabel() { return delegate.memoryByLabel(); }
        @Override public GpuCommandEncoder encoder() { return delegate.encoder(); }
        @Override public GpuQueue queue() { return delegate.queue(); }
        @Override public void close() { delegate.close(); }
        @Override public GpuComputePipeline pipeline(PipelineDescriptor descriptor) {
            return new GpuComputePipeline() {
                @Override public GpuDevice device() { return CopyOnlyDevice.this; }
                @Override public PipelineDescriptor descriptor() { return descriptor; }
                @Override public void close() { }
            };
        }
    }
}
