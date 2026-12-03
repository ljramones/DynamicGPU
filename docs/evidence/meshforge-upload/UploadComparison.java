import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import org.dynamisengine.gpu.api.upload.GpuGeometryUploadPlan;
import org.dynamisengine.gpu.bench.ingest.DefaultGeometryUploadValidation;
import org.dynamisengine.gpu.bench.ingest.meshforge.VulkanHarnessContext;
import org.dynamisengine.gpu.bench.ingest.meshforge.VulkanLoaderBootstrap;
import org.dynamisengine.gpu.vulkan.upload.VulkanGpuUploadExecutor;
import org.dynamisengine.meshforge.api.Packers;
import org.dynamisengine.meshforge.runtime.RuntimeGeometryPayload;
import org.dynamisengine.meshforge.runtime.cache.RuntimeGeometryLoader;
import org.dynamisengine.meshforge.loader.MeshLoaders;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkPhysicalDeviceProperties;

public class UploadComparison {
  public static void main(String[] args) throws Throwable {
    String variant = args[0];
    var adapter = Class.forName("org.dynamisengine.gpu."
        + (variant.equals("baseline") ? "bench.ingest.meshforge" : "meshforge") + ".MeshForgeRuntimePlanAdapter");
    var prepare = MethodHandles.publicLookup().findStatic(adapter,
        variant.equals("borrowed") ? "borrowPlan" : "toApiPlan",
        MethodType.methodType(GpuGeometryUploadPlan.class, RuntimeGeometryPayload.class));
    var loader = new RuntimeGeometryLoader(MeshLoaders.defaultsFast(), Packers.realtimeFast());
    var validation = new DefaultGeometryUploadValidation();
    VulkanLoaderBootstrap.bootstrap();
    try (var ctx = VulkanHarnessContext.create(); var vk = new VulkanGpuUploadExecutor(
        ctx.device(), ctx.physicalDevice(), ctx.commandPool(), ctx.graphicsQueue()); var stack = MemoryStack.stackPush()) {
      var props = VkPhysicalDeviceProperties.calloc(stack);
      VK10.vkGetPhysicalDeviceProperties(ctx.physicalDevice(), props);
      System.out.println("device " + props.deviceNameString() + " upload " + vk.mode());
      for (int f = 1; f < args.length; f++) {
        Path asset = Path.of(args[f]);
        Path cache = Files.createTempFile("upload-comparison", ".mfgc");
        RuntimeGeometryPayload payload;
        try {
          loader.load(asset, cache, true);
          payload = loader.load(asset, cache, false).payload();
        } finally {
          Files.deleteIfExists(cache);
        }
        var reference = (GpuGeometryUploadPlan) prepare.invokeExact(payload);
        if (!reference.vertexData().equals(payload.vertexBytes()) || !reference.indexData().equals(payload.indexBytes())) {
          throw new AssertionError("Upload bytes differ from packed input");
        }
        var digest = MessageDigest.getInstance("SHA-256");
        digest.update(reference.vertexData().duplicate());
        digest.update(reference.indexData().duplicate());
        System.out.println("input " + asset.getFileName() + " bytes "
            + (reference.vertexData().remaining() + reference.indexData().remaining()) + " sha256 "
            + HexFormat.of().formatHex(digest.digest()) + " layout " + reference.vertexLayout()
            + " index " + reference.indexType() + " draws " + reference.submeshes().size());
        for (int i = -24; i < 40; i++) {
          long start = System.nanoTime();
          var plan = (GpuGeometryUploadPlan) prepare.invokeExact(payload);
          long ready = System.nanoTime();
          try (var mesh = vk.upload(plan)) {
            long done = System.nanoTime();
            validation.validateUploadedResource(plan, mesh, validation.validatePlan(plan));
            if (i >= 0) {
              System.out.println("sample," + variant + "," + asset.getFileName() + "," + i + ","
                  + (ready - start) + "," + (done - ready) + "," + (done - start));
            }
          }
        }
      }
    }
  }
}
