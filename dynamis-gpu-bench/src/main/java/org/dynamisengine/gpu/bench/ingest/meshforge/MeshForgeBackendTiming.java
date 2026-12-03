package org.dynamisengine.gpu.bench.ingest.meshforge;

import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.List;
import org.dynamisengine.gpu.api.upload.GpuUploadExecutor;
import org.dynamisengine.gpu.bench.ingest.DefaultGeometryUploadValidation;
import org.dynamisengine.gpu.meshforge.MeshForgeRuntimePlanAdapter;
import org.dynamisengine.gpu.metal.MetalGpuUploadExecutor;
import org.dynamisengine.gpu.metal.MetalProvider;
import org.dynamisengine.gpu.vulkan.upload.VulkanGpuUploadExecutor;
import org.dynamisengine.meshforge.api.Packers;
import org.dynamisengine.meshforge.gpu.RuntimeGeometryPayload;
import org.dynamisengine.meshforge.gpu.cache.RuntimeGeometryLoader;
import org.dynamisengine.meshforge.loader.MeshLoaders;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkPhysicalDeviceProperties;

/** Times a cached load or a forced rebuild through CPU payload or completed device-local vertex/index upload. */
public final class MeshForgeBackendTiming {
    private MeshForgeBackendTiming() {}

    public static void main(String[] args) throws Exception {
        if (args.length != 5) {
            throw new IllegalArgumentException("Expected <cpu|metal|vulkan> <none|borrowed|snapshot> <fixture-dir> <cache-dir> <cache|rebuild>");
        }
        String backend = args[0];
        String ownership = args[1];
        if (backend.equals("cpu") ? !ownership.equals("none") : !List.of("borrowed", "snapshot").contains(ownership)) {
            throw new IllegalArgumentException("Use none for CPU, or borrowed/snapshot for a GPU");
        }
        Path fixtures = Path.of(args[2]);
        Path caches = Files.createDirectories(Path.of(args[3]));
        boolean rebuild = switch (args[4]) {
            case "cache" -> false;
            case "rebuild" -> true;
            default -> throw new IllegalArgumentException("Use cache or rebuild");
        };
        switch (backend) {
            case "cpu" -> run(backend, ownership, fixtures, caches, rebuild, null);
            case "metal" -> {
                var adapter = new MetalProvider().adapters().getFirst();
                try (var device = adapter.open()) {
                    var executor = new MetalGpuUploadExecutor(device);
                    System.err.println("Metal device: " + adapter.name());
                    run(backend, ownership, fixtures, caches, rebuild, executor);
                }
            }
            case "vulkan" -> {
                VulkanLoaderBootstrap.bootstrap();
                try (var ctx = VulkanHarnessContext.create();
                     var executor = new VulkanGpuUploadExecutor(ctx.device(), ctx.physicalDevice(), ctx.commandPool(), ctx.graphicsQueue());
                     var stack = MemoryStack.stackPush()) {
                    var properties = VkPhysicalDeviceProperties.calloc(stack);
                    VK10.vkGetPhysicalDeviceProperties(ctx.physicalDevice(), properties);
                    System.err.println("Vulkan device: " + properties.deviceNameString() + ", " + executor.mode());
                    run(backend, ownership, fixtures, caches, rebuild, executor);
                }
            }
            default -> throw new IllegalArgumentException("Unknown backend: " + backend);
        }
    }

    private static void run(String backend, String ownership, Path fixtures, Path caches, boolean rebuild, GpuUploadExecutor executor)
            throws Exception {
        var loader = new RuntimeGeometryLoader(MeshLoaders.defaultsFast(), Packers.realtimeFast());
        var validator = new DefaultGeometryUploadValidation();
        List<Path> assets;
        try (var files = Files.list(fixtures)) {
            assets = files.filter(p -> p.getFileName().toString().endsWith(".obj")).sorted().toList();
        }
        if (assets.isEmpty()) throw new IllegalArgumentException("No OBJ fixtures in " + fixtures);
        System.out.println("source,backend,ownership,asset,bytes,sha256,sample,load_ns,plan_ns,upload_ns,total_ns");
        for (Path asset : assets) {
            Path cache = caches.resolve(asset.getFileName() + ".mfgc");
            loader.prebuild(asset, cache, false);
            var expected = loader.load(asset, cache, false).payload();
            String checksum = digest(expected);
            long bytes = (long) expected.vertexBytes().remaining()
                    + (expected.indexBytes() == null ? 0 : expected.indexBytes().remaining());
            int warmup = rebuild ? 3 : 12;
            int samples = rebuild ? 9 : 30;
            for (int i = -warmup; i < samples; i++) {
                long start = System.nanoTime();
                var loaded = loader.load(asset, cache, rebuild);
                long ready = System.nanoTime();
                long planned = ready;
                long done = ready;
                var payload = loaded.payload();
                if (executor != null) {
                    var plan = ownership.equals("borrowed") ? MeshForgeRuntimePlanAdapter.borrowPlan(payload)
                            : MeshForgeRuntimePlanAdapter.toApiPlan(payload);
                    planned = System.nanoTime();
                    try (var mesh = executor.upload(plan)) {
                        done = System.nanoTime();
                        validator.validateUploadedResource(plan, mesh, validator.validatePlan(plan));
                    }
                }
                var expectedSource = rebuild ? RuntimeGeometryLoader.Source.REBUILT : RuntimeGeometryLoader.Source.CACHE;
                if (loaded.source() != expectedSource) throw new IllegalStateException("Unexpected source " + loaded.source());
                if (i == 0 && !digest(payload).equals(checksum)) throw new IllegalStateException("Inconsistent payload");
                if (i >= 0) {
                    System.out.printf("%s,%s,%s,%s,%d,%s,%d,%d,%d,%d,%d%n", rebuild ? "rebuild" : "cache", backend, ownership, asset.getFileName(),
                            bytes, checksum, i, ready - start, planned - ready, done - planned, done - start);
                }
            }
        }
    }

    private static String digest(RuntimeGeometryPayload payload) throws Exception {
        var hash = MessageDigest.getInstance("SHA-256");
        hash.update(payload.vertexBytes().duplicate());
        if (payload.indexBytes() != null) hash.update(payload.indexBytes().duplicate());
        return HexFormat.of().formatHex(hash.digest());
    }
}
