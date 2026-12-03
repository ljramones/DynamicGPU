package org.dynamisengine.meshforge.demo;

import org.dynamisengine.gpu.api.error.GpuException;
import org.dynamisengine.gpu.bench.ingest.meshforge.VulkanHarnessContext;
import org.dynamisengine.gpu.bench.ingest.meshforge.VulkanLoaderBootstrap;

/** Vulkan preflight for the MeshForge mesh-shader smoke renderer. */
public final class VulkanPreflight {
    private VulkanPreflight() {}

    public static boolean checkVulkanLoader() {
        try {
            VulkanLoaderBootstrap.bootstrap();
            var report = VulkanHarnessContext.probe();
            System.out.println(report.detail() == null ? report.stage() : report.stage() + ": " + report.detail());
            return report.resultCode() == 0;
        } catch (GpuException | RuntimeException | LinkageError e) {
            System.err.println("Vulkan preflight failed: " + e.getMessage());
            return false;
        }
    }

    public static void printMacOsSetupHint() {
        System.out.println("Set VULKAN_SDK to the SDK's macOS directory and VK_DRIVER_FILES to its MoltenVK ICD manifest.");
    }

    public static void main(String[] args) {
        if (!checkVulkanLoader()) printMacOsSetupHint();
    }
}
