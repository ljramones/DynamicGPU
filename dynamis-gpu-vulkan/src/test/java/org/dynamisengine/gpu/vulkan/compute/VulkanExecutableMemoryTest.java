package org.dynamisengine.gpu.vulkan.compute;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertEquals;

class VulkanExecutableMemoryTest {
    @Test void acceptsAllocationsWithExplicitUnits() {
        assertEquals(16384, VulkanExecutableMemory.statisticBytes("LDS size", "Size of LDS in bytes.", 16384));
        assertEquals(1024, VulkanExecutableMemory.statisticBytes("Shared memory (KiB)", "", 1));
        assertEquals(0, VulkanExecutableMemory.statisticBytes("Workgroup memory bytes", "", 0));
    }

    @Test void unrelatedStatisticsAndUndocumentedUnitsLeaveReflectionInCharge() {
        assertEquals(-1, VulkanExecutableMemory.statisticBytes("LDS blocks", "each block is 512 bytes", 3));
        assertEquals(-1, VulkanExecutableMemory.statisticBytes("Shared memory transactions", "Bytes transferred", 128));
        assertEquals(-1, VulkanExecutableMemory.statisticBytes("LDS size", "In implementation-defined units", 32));
    }
}
