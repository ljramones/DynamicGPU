package org.dynamisengine.gpu.vulkan.upload;

import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;
import org.dynamisengine.gpu.api.error.GpuException;
import org.dynamisengine.gpu.vulkan.memory.VulkanBufferAlloc;
import org.dynamisengine.gpu.vulkan.memory.VulkanBufferOps;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkPhysicalDevice;

import static org.lwjgl.vulkan.VK10.VK_SUCCESS;
import static org.lwjgl.vulkan.VK10.vkDeviceWaitIdle;
import static org.lwjgl.vulkan.VK10.vkDestroyBuffer;
import static org.lwjgl.vulkan.VK10.vkFreeMemory;

/**
 * Reuses device-local Vulkan buffer allocations across uploads to reduce allocation churn.
 */
final class VulkanDeviceLocalBufferPool implements AutoCloseable {
  interface Backend {
    VulkanBufferAlloc allocate(MemoryStack stack, int size, int usage) throws GpuException;
    void awaitLastUse();
    void destroy(VulkanBufferAlloc allocation);
  }

  private final Object lock;
  private final Backend backend;
  private final Map<PoolKey, ArrayDeque<VulkanBufferAlloc>> freeByKey = new HashMap<>();
  private boolean closed;

  VulkanDeviceLocalBufferPool(VkDevice device, VkPhysicalDevice physicalDevice, Object executorLock) {
    this(executorLock, new Backend() {
      public VulkanBufferAlloc allocate(MemoryStack stack, int size, int usage) throws GpuException {
        return VulkanBufferOps.createBuffer(device, physicalDevice, stack, size, usage,
            VulkanGpuUploadExecutor.toVkMemoryProperties(
                org.dynamisengine.gpu.api.buffer.GpuMemoryLocation.DEVICE_LOCAL));
      }
      public void awaitLastUse() {
        int result = vkDeviceWaitIdle(device);
        if (result != VK_SUCCESS) {
          throw new IllegalStateException("vkDeviceWaitIdle before buffer retirement failed: " + result);
        }
      }
      public void destroy(VulkanBufferAlloc allocation) {
        vkDestroyBuffer(device, allocation.buffer(), null);
        vkFreeMemory(device, allocation.memory(), null);
      }
    });
  }

  VulkanDeviceLocalBufferPool(Backend backend) {
    this(new Object(), backend);
  }

  private VulkanDeviceLocalBufferPool(Object lock, Backend backend) {
    this.lock = Objects.requireNonNull(lock);
    this.backend = Objects.requireNonNull(backend);
  }

  Lease acquire(MemoryStack stack, int requestedSizeBytes, int usageFlags) throws GpuException {
    synchronized (lock) {
      if (closed) throw new IllegalStateException("VulkanDeviceLocalBufferPool is closed");
      if (requestedSizeBytes <= 0) throw new IllegalArgumentException("requestedSizeBytes must be > 0");
      int bucket = roundUpToPowerOfTwo(requestedSizeBytes);
      var key = new PoolKey(usageFlags, bucket);
      var available = freeByKey.get(key);
      var allocation = available == null ? null : available.pollFirst();
      if (allocation == null) allocation = backend.allocate(stack, bucket, usageFlags);
      return new Lease(key, allocation, requestedSizeBytes);
    }
  }

  @Override public void close() {
    synchronized (lock) {
      if (closed) return;
      closed = true;
      freeByKey.values().forEach(allocations -> allocations.forEach(backend::destroy));
      freeByKey.clear();
    }
  }

  private static int roundUpToPowerOfTwo(int value) {
    if (value > 1 << 30) return value;
    return Integer.highestOneBit(Math.max(256, value) - 1) << 1;
  }

  private record PoolKey(int usageFlags, int bucketSize) {}

  final class Lease {
    private final PoolKey key;
    private final VulkanBufferAlloc allocation;
    private final int requestedSizeBytes;
    private boolean released;

    private Lease(PoolKey key, VulkanBufferAlloc allocation, int requestedSizeBytes) {
      this.key = key;
      this.allocation = allocation;
      this.requestedSizeBytes = requestedSizeBytes;
    }

    long bufferHandle() { return allocation.buffer(); }
    long memoryHandle() { return allocation.memory(); }
    int requestedSizeBytes() { return requestedSizeBytes; }
    Runnable releaseAction() { return () -> release(true); }

    /** Before submission or after the upload fence, a private lease has no further GPU users. */
    void releaseUndelivered() { release(false); }

    private void release(boolean waitForConsumer) {
      synchronized (lock) {
        if (released) return;
        if (waitForConsumer) backend.awaitLastUse();
        if (closed) backend.destroy(allocation);
        else freeByKey.computeIfAbsent(key, unused -> new ArrayDeque<>()).addFirst(allocation);
        released = true;
      }
    }
  }
}
