package org.dynamisengine.gpu.vulkan.compute;

import org.dynamisengine.gpu.api.compute.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.*;
import java.time.Duration;
import java.util.Set;
import static org.junit.jupiter.api.Assertions.*;
import static org.lwjgl.vulkan.VK10.*;

@EnabledIfSystemProperty(named = "compute.vulkan.required", matches = "true")
class VulkanRendererDeviceTest {
    @Test void attachesToTheHostsQueueAndLeavesDeviceAliveAfterDetach() {
        var instance = VulkanProvider.instance();
        try (var stack = MemoryStack.stackPush()) {
            var physical = VulkanProvider.physicals(instance).getFirst();
            int family = VulkanProvider.family(physical);
            var queues = VkDeviceQueueCreateInfo.calloc(1, stack);
            queues.get(0).sType$Default().queueFamilyIndex(family).pQueuePriorities(stack.floats(1));
            var info = VkDeviceCreateInfo.calloc(stack).sType$Default().pQueueCreateInfos(queues);
            if (VulkanProvider.extension(physical, "VK_KHR_portability_subset"))
                info.ppEnabledExtensionNames(stack.pointers(stack.UTF8("VK_KHR_portability_subset")));
            var pointer = stack.mallocPointer(1);
            assertEquals(VK_SUCCESS, vkCreateDevice(physical, info, null, pointer));
            var host = new VkDevice(pointer.get(0), physical, info);
            try {
                vkGetDeviceQueue(host, family, 0, pointer);
                var queue = new VkQueue(pointer.get(0), host);
                try (var resources = VulkanProvider.attachRenderer(queue, family)) {
                    assertSame(resources, VulkanProvider.rendererDevice(host.address()));
                    assertEquals(queue.address(), resources.interop().nativeDevice().queue());
                    assertThrows(IllegalStateException.class, () -> VulkanProvider.attachRenderer(queue, family));
                    var desc = new ImageDescriptor(ImageDescriptor.Shape.D2, 5, 1, 1, ImageDescriptor.Format.R8_UNORM,
                            Set.of(ImageDescriptor.Usage.SAMPLED, ImageDescriptor.Usage.TRANSFER_SOURCE, ImageDescriptor.Usage.TRANSFER_DESTINATION));
                    try (var image = resources.createImage(desc); var encoder = resources.encoder()) {
                        byte[] pixels = {5, 4, 3, 2, 1};
                        GpuImages.upload(encoder, image, pixels);
                        try (var uploaded = resources.queue().submit(encoder)) {
                            assertTrue(uploaded.await(Duration.ofSeconds(20)));
                            assertArrayEquals(pixels, GpuImages.readback(image, Duration.ofSeconds(20)));
                        }
                    }
                }
                assertThrows(ComputeException.class, () -> VulkanProvider.rendererDevice(host.address()));
                assertEquals(VK_SUCCESS, vkDeviceWaitIdle(host));
            } finally { vkDestroyDevice(host, null); }
        } finally { vkDestroyInstance(instance, null); }
    }
}
