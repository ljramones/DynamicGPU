package org.dynamisengine.gpu.vulkan.upload;

import org.dynamisengine.gpu.api.buffer.GpuBufferUsage;
import org.dynamisengine.gpu.api.buffer.GpuMemoryLocation;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;

class VulkanGpuUploadExecutorTest {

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
