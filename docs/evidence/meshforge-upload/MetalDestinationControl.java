import java.nio.file.Files;
import java.nio.file.Path;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.bench.ingest.meshforge.VulkanHarnessContext;
import org.dynamisengine.gpu.bench.ingest.meshforge.VulkanLoaderBootstrap;
import org.dynamisengine.gpu.meshforge.MeshForgeRuntimePlanAdapter;
import org.dynamisengine.gpu.metal.*;
import org.dynamisengine.gpu.vulkan.upload.VulkanGpuUploadExecutor;
import org.dynamisengine.meshforge.api.Packers;
import org.dynamisengine.meshforge.gpu.cache.RuntimeGeometryLoader;
import org.dynamisengine.meshforge.loader.MeshLoaders;

/** Allocation-only control. Each upload and resource release completes before another starts. */
public final class MetalDestinationControl {
    private static final class DeviceControl implements GpuDevice {
        final GpuDevice device;
        final GpuBuffer[] owners = new GpuBuffer[2];
        boolean reuse;
        int slot;

        DeviceControl(GpuDevice device) { this.device = device; }

        @Override public GpuBuffer allocate(BufferDescriptor descriptor) {
            if (!reuse || descriptor.placement() != Placement.PRIVATE) return device.allocate(descriptor);
            int i = slot++;
            if (owners[i] == null) owners[i] = device.allocate(descriptor);
            if (!owners[i].descriptor().equals(descriptor)) throw new AssertionError("Mismatched destination");
            return owners[i].slice(0, descriptor.bytes());
        }

        @Override public GpuAdapter adapter() { return device.adapter(); }
        @Override public GpuComputePipeline pipeline(PipelineDescriptor descriptor) { return device.pipeline(descriptor); }
        @Override public GpuQueue queue() { return device.queue(); }
        @Override public GpuCommandEncoder encoder() { return device.encoder(); }
        @Override public GpuInterop interop() { return device.interop(); }
        @Override public void close() { for (var owner : owners) if (owner != null) owner.close(); }
    }

    public static void main(String[] args) throws Exception {
        var loader = new RuntimeGeometryLoader(MeshLoaders.defaultsFast(), Packers.realtimeFast());
        var adapter = new MetalProvider().adapters().getFirst();
        VulkanLoaderBootstrap.bootstrap();
        try (var device = adapter.open(); var ctx = VulkanHarnessContext.create();
             var vk = new VulkanGpuUploadExecutor(ctx.device(), ctx.physicalDevice(), ctx.commandPool(), ctx.graphicsQueue())) {
            for (String asset : args) {
                Path cache = Files.createTempFile("meshforge-control", ".mfgc");
                try (var control = new DeviceControl(device); var metal = new MetalGpuUploadExecutor(control)) {
                    var path = Path.of(asset);
                    loader.load(path, cache, true);
                    var payload = loader.load(path, cache, false).payload();
                    var plan = MeshForgeRuntimePlanAdapter.borrowPlan(payload);
                    for (int i = -24; i < 60; i++) {
                        for (int step = 0; step < 3; step++) {
                            int mode = Math.floorMod(i + (i % 2 == 0 ? step : -step), 3);
                            control.reuse = mode == 1;
                            control.slot = 0;
                            long before = device.memoryStats().blockAllocations();
                            long start = System.nanoTime();
                            try (var mesh = (mode == 2 ? vk : metal).upload(plan)) {
                                long duration = System.nanoTime() - start;
                                if (!mesh.isIndexed() || mesh.vertexBuffer().sizeBytes() != plan.vertexData().remaining()
                                        || mesh.indexBuffer().sizeBytes() != plan.indexData().remaining()) throw new AssertionError();
                                if (i >= 0) System.out.printf("sample,%s,%d,%s,%d,%d%n", path.getFileName(), i,
                                        switch (mode) { case 0 -> "Metal"; case 1 -> "Metal-reused"; default -> "Vulkan"; },
                                        duration, device.memoryStats().blockAllocations() - before);
                            }
                        }
                    }
                } finally { Files.deleteIfExists(cache); }
            }
        }
    }
}
