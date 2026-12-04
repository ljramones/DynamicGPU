package org.dynamisengine.gpu.vulkan.upload;

import org.dynamisengine.gpu.api.buffer.GpuBufferUsage;
import org.dynamisengine.gpu.api.buffer.GpuMemoryLocation;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.dynamisengine.gpu.api.error.GpuErrorCode;
import org.dynamisengine.gpu.api.error.GpuException;
import org.dynamisengine.gpu.vulkan.memory.VulkanBufferAlloc;
import org.junit.jupiter.api.Test;
import org.lwjgl.system.MemoryStack;

import static org.junit.jupiter.api.Assertions.*;

import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;

class VulkanGpuUploadExecutorTest {

  @Test
  void timedOutBatchKeepsItsCommandBufferFenceAndStagingUntilCompletion() throws Exception {
    var retired = new ArrayList<VulkanGpuUploadExecutor.PendingSubmission>();
    var queue = new VulkanGpuUploadExecutor.PendingUploads(retired::add);
    var batch = new VulkanGpuUploadExecutor.PendingSubmission(1, 2, 3, List.of(), 4);
    queue.add(batch);
    assertThrows(GpuException.class, () -> queue.collect(fence -> {
      assertEquals(3, fence);
      throw new GpuException(GpuErrorCode.BACKEND_INIT_FAILED, "fence timeout", true);
    }));
    assertNull(queue.collect(fence -> false));
    assertTrue(retired.isEmpty());
    assertSame(batch, queue.peek());
    assertThrows(IllegalStateException.class, () -> queue.add(batch));
    assertSame(batch, queue.collect(fence -> true));
    assertEquals(List.of(batch), retired);
    assertNull(queue.peek());
  }

  @Test
  void discardingAnUndeliveredLeaseNeedsOnlyTheCompletedUploadFence() throws Exception {
    var destroyed = new ArrayList<Long>();
    try (var pool = new VulkanDeviceLocalBufferPool(new VulkanDeviceLocalBufferPool.Backend() {
      public VulkanBufferAlloc allocate(MemoryStack stack, int size, int usage) {
        return new VulkanBufferAlloc(1, 2);
      }
      public void awaitLastUse() { fail("An undelivered buffer has no renderer work to wait for"); }
      public void destroy(VulkanBufferAlloc allocation) { destroyed.add(allocation.buffer()); }
    }); var stack = MemoryStack.stackPush()) {
      var lease = pool.acquire(stack, 16, 1);
      lease.releaseUndelivered();
      var reused = pool.acquire(stack, 16, 1);
      assertEquals(lease.bufferHandle(), reused.bufferHandle());
      reused.releaseUndelivered();
    }
    assertEquals(List.of(1L), destroyed);
  }

  @Test
  void poolClosesIdleBuffersAndRetiresEachLiveLeaseAfterItsLastGpuUse() throws Exception {
    var waiting = new CountDownLatch(1);
    var gpuFinished = new CountDownLatch(1);
    var next = new AtomicInteger();
    var destroyed = new java.util.concurrent.CopyOnWriteArrayList<Long>();
    var pool = new VulkanDeviceLocalBufferPool(new VulkanDeviceLocalBufferPool.Backend() {
      public VulkanBufferAlloc allocate(MemoryStack stack, int size, int usage) {
        int n = next.incrementAndGet();
        return new VulkanBufferAlloc(n, n + 100);
      }
      public void destroy(VulkanBufferAlloc allocation) { destroyed.add(allocation.buffer()); }
      public void awaitLastUse() {
        waiting.countDown();
        try {
          assertTrue(gpuFinished.await(5, TimeUnit.SECONDS));
        } catch (InterruptedException e) {
          throw new AssertionError(e);
        }
      }
    });
    try (var stack = MemoryStack.stackPush(); var workers = Executors.newFixedThreadPool(2)) {
      var held = pool.acquire(stack, 16, 1);
      var other = pool.acquire(stack, 16, 1);
      var release = workers.submit(held.releaseAction());
      try {
        assertTrue(waiting.await(5, TimeUnit.SECONDS));
        assertTrue(destroyed.isEmpty());
      } finally {
        gpuFinished.countDown();
      }
      release.get(5, TimeUnit.SECONDS);
      var reused = pool.acquire(stack, 16, 1);
      assertEquals(held.bufferHandle(), reused.bufferHandle());
      reused.releaseAction().run();
      pool.close();
      assertEquals(List.of(held.bufferHandle()), destroyed);
      var first = workers.submit(other.releaseAction());
      var second = workers.submit(other.releaseAction());
      first.get(5, TimeUnit.SECONDS);
      second.get(5, TimeUnit.SECONDS);
      assertEquals(List.of(held.bufferHandle(), other.bufferHandle()), destroyed);
      assertThrows(IllegalStateException.class, () -> pool.acquire(stack, 16, 1));
    }
  }

  @Test
  void mapsBufferUsageToVulkanFlags() {
    assertEquals(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VulkanGpuUploadExecutor.toVkBufferUsage(GpuBufferUsage.VERTEX));
    assertEquals(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VulkanGpuUploadExecutor.toVkBufferUsage(GpuBufferUsage.INDEX));
    assertEquals(VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VulkanGpuUploadExecutor.toVkBufferUsage(GpuBufferUsage.TRANSFER_SRC));
    assertEquals(VK_BUFFER_USAGE_TRANSFER_DST_BIT, VulkanGpuUploadExecutor.toVkBufferUsage(GpuBufferUsage.TRANSFER_DST));
  }

  @Test
  void mapsMemoryLocationToVulkanFlags() {
    assertEquals(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VulkanGpuUploadExecutor.toVkMemoryProperties(GpuMemoryLocation.DEVICE_LOCAL));
    assertEquals(
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VulkanGpuUploadExecutor.toVkMemoryProperties(GpuMemoryLocation.HOST_VISIBLE));
  }
}
