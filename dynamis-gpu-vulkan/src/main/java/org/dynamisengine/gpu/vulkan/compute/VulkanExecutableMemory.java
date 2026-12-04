package org.dynamisengine.gpu.vulkan.compute;

import java.util.Locale;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.*;
import static org.lwjgl.vulkan.KHRPipelineExecutableProperties.*;
import static org.lwjgl.vulkan.VK10.*;
import static org.dynamisengine.gpu.vulkan.compute.VulkanProvider.check;

/** VK_KHR_pipeline_executable_properties leaves statistic names and units to the driver. */
final class VulkanExecutableMemory {
    private VulkanExecutableMemory() {}

    static boolean supported(VkPhysicalDevice physical, MemoryStack stack) {
        if (!VulkanProvider.extension(physical, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) return false;
        var feature = VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR.calloc(stack).sType$Default();
        var query = VkPhysicalDeviceFeatures2.calloc(stack).sType$Default().pNext(feature.address());
        VK11.vkGetPhysicalDeviceFeatures2(physical, query);
        return feature.pipelineExecutableInfo();
    }

    static long bytes(VkDevice device, long pipeline) {
        try (var stack = MemoryStack.stackPush()) {
            var query = VkPipelineInfoKHR.calloc(stack).sType$Default().pipeline(pipeline);
            var count = stack.ints(0);
            while (true) {
                check(vkGetPipelineExecutablePropertiesKHR(device, query, count, null), "count pipeline executables");
                if (count.get(0) == 0) return -1;
                try (var properties = VkPipelineExecutablePropertiesKHR.calloc(count.get(0))) {
                    properties.forEach(p -> p.sType$Default());
                    int result = vkGetPipelineExecutablePropertiesKHR(device, query, count, properties);
                    if (result == VK_INCOMPLETE) continue;
                    check(result, "query pipeline executables");
                    long max = -1;
                    for (int i = 0; i < count.get(0); i++) {
                        if ((properties.get(i).stages() & VK_SHADER_STAGE_COMPUTE_BIT) != 0)
                            max = Math.max(max, executableBytes(device, pipeline, i));
                    }
                    return max;
                }
            }
        }
    }

    private static long executableBytes(VkDevice device, long pipeline, int index) {
        try (var stack = MemoryStack.stackPush()) {
            var query = VkPipelineExecutableInfoKHR.calloc(stack).sType$Default().pipeline(pipeline).executableIndex(index);
            var count = stack.ints(0);
            while (true) {
                check(vkGetPipelineExecutableStatisticsKHR(device, query, count, null), "count pipeline statistics");
                if (count.get(0) == 0) return -1;
                try (var stats = VkPipelineExecutableStatisticKHR.calloc(count.get(0))) {
                    stats.forEach(s -> s.sType$Default());
                    int result = vkGetPipelineExecutableStatisticsKHR(device, query, count, stats);
                    if (result == VK_INCOMPLETE) continue;
                    check(result, "query pipeline statistics");
                    long max = -1;
                    for (int i = 0; i < count.get(0); i++) {
                        var stat = stats.get(i);
                        if (stat.format() == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR
                                || stat.format() == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) {
                            long value = stat.value().i64();
                            if (value >= 0) max = Math.max(max, statisticBytes(stat.nameString(), stat.descriptionString(), value));
                        }
                    }
                    return max;
                }
            }
        }
    }

    static long statisticBytes(String name, String description, long value) {
        String label = name.toLowerCase(Locale.ROOT).strip();
        String text = label + " " + description.toLowerCase(Locale.ROOT);
        // Disassembly counts, spill traffic, available memory, and LDS blocks have different units.
        String subject = label.replaceFirst("\\s*\\((bytes|kib)\\)$", "").replaceFirst(" (in )?(bytes|kib)$", "");
        if (!subject.matches("(shared memory|workgroup memory|work-group memory|threadgroup memory|lds|slm)( size| usage| used| allocation)?"))
            return -1;
        if (text.matches(".*\\b(kib|kibibytes)\\b.*")) return Math.multiplyExact(value, 1024);
        if (text.matches(".*\\bbytes?\\b.*")) return value;
        return -1;
    }
}
