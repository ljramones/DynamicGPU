package org.dynamisengine.gpu.vulkan.upload;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BiFunction;
import java.util.function.Consumer;
import org.dynamisengine.gpu.api.buffer.GpuBufferUsage;
import org.dynamisengine.gpu.api.buffer.GpuMemoryLocation;
import org.dynamisengine.gpu.api.error.GpuErrorCode;
import org.dynamisengine.gpu.api.error.GpuException;
import org.dynamisengine.gpu.api.resource.GpuMeshResource;
import org.dynamisengine.gpu.api.upload.GpuGeometryUploadPlan;
import org.dynamisengine.gpu.api.upload.GpuUploadExecutor;
import org.dynamisengine.gpu.vulkan.buffer.VulkanGpuBuffer;
import org.dynamisengine.gpu.vulkan.memory.VulkanBufferAlloc;
import org.dynamisengine.gpu.vulkan.memory.VulkanBufferOps;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkCommandBufferAllocateInfo;
import org.lwjgl.vulkan.VkCommandBufferBeginInfo;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkFenceCreateInfo;
import org.lwjgl.vulkan.VkPhysicalDevice;
import org.lwjgl.vulkan.VkQueue;
import org.lwjgl.vulkan.VkSubmitInfo;

import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
import static org.lwjgl.vulkan.VK10.VK_FENCE_CREATE_SIGNALED_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
import static org.lwjgl.vulkan.VK10.VK_NOT_READY;
import static org.lwjgl.vulkan.VK10.VK_NULL_HANDLE;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SUBMIT_INFO;
import static org.lwjgl.vulkan.VK10.VK_SUCCESS;
import static org.lwjgl.vulkan.VK10.vkAllocateCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkBeginCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkCmdCopyBuffer;
import static org.lwjgl.vulkan.VK10.vkCreateFence;
import static org.lwjgl.vulkan.VK10.vkEndCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkQueueSubmit;

/**
 * Vulkan implementation of {@link GpuUploadExecutor} for runtime geometry payloads.
 */
public final class VulkanGpuUploadExecutor implements GpuUploadExecutor, AutoCloseable {
  public enum UploadPathMode {
    SIMPLE,
    OPTIMIZED,
    OPTIMIZED_DEFERRED
  }

  private static final long DEFAULT_FENCE_WAIT_NANOS = 5_000_000_000L;
  private static final boolean DEBUG_UPLOAD =
      Boolean.parseBoolean(System.getProperty("dynamisgpu.upload.debug", "false"))
          || Boolean.parseBoolean(System.getenv().getOrDefault("DYNAMISGPU_UPLOAD_DEBUG", "false"));

  private final VkDevice device;
  private final VkPhysicalDevice physicalDevice;
  private final long commandPool;
  private final VkQueue graphicsQueue;
  private final UploadPathMode mode;
  private final VulkanUploadArena uploadArena;
  private final VulkanDeviceLocalBufferPool deviceBufferPool;
  private final BiFunction<String, Integer, GpuException> vkFailure;
  private final PendingUploads pendingSubmissions = new PendingUploads(this::retireSubmission);
  private boolean closed;
  private final AtomicLong nextSubmissionId = new AtomicLong(1L);
  private final VulkanUploadValidator validator;
  private final VulkanUploadSyncOps syncOps;

  public VulkanGpuUploadExecutor(
      VkDevice device,
      VkPhysicalDevice physicalDevice,
      long commandPool,
      VkQueue graphicsQueue) {
    this(device, physicalDevice, commandPool, graphicsQueue, UploadPathMode.OPTIMIZED);
  }

  public VulkanGpuUploadExecutor(
      VkDevice device,
      VkPhysicalDevice physicalDevice,
      long commandPool,
      VkQueue graphicsQueue,
      UploadPathMode mode) {
    this.device = Objects.requireNonNull(device, "device");
    this.physicalDevice = Objects.requireNonNull(physicalDevice, "physicalDevice");
    if (commandPool == 0L) {
      throw new IllegalArgumentException("commandPool must not be VK_NULL_HANDLE");
    }
    this.commandPool = commandPool;
    this.graphicsQueue = Objects.requireNonNull(graphicsQueue, "graphicsQueue");
    this.mode = Objects.requireNonNull(mode, "mode");
    this.vkFailure =
        (op, code) ->
            new GpuException(
                GpuErrorCode.BACKEND_INIT_FAILED, op + " failed with code " + code, false);
    boolean optimizedMode = mode != UploadPathMode.SIMPLE;
    this.uploadArena = optimizedMode ? createUploadArena(device, physicalDevice) : null;
    this.deviceBufferPool =
        optimizedMode
            ? new VulkanDeviceLocalBufferPool(device, physicalDevice, this)
            : null;
    this.validator = new VulkanUploadValidator(DEBUG_UPLOAD);
    this.syncOps = new VulkanUploadSyncOps(device, commandPool, vkFailure, DEBUG_UPLOAD);
  }

  @Override
  public synchronized GpuMeshResource upload(GpuGeometryUploadPlan plan) throws GpuException {
    ensureOpen();
    if (mode == UploadPathMode.SIMPLE) {
      return uploadSimple(plan);
    }
    return uploadBatch(List.of(plan)).get(0);
  }

  public synchronized List<GpuMeshResource> uploadBatch(List<GpuGeometryUploadPlan> plans)
      throws GpuException {
    ensureOpen();
    if (mode == UploadPathMode.SIMPLE) {
      ArrayList<GpuMeshResource> resources = new ArrayList<>(plans.size());
      for (GpuGeometryUploadPlan plan : plans) {
        resources.add(uploadSimple(plan));
      }
      return List.copyOf(resources);
    }
    DeferredUploadBatch pending = submitBatchDeferred(plans);
    return completeDeferredBatch(pending, DEFAULT_FENCE_WAIT_NANOS);
  }

  public synchronized DeferredUploadBatch submitBatchDeferred(List<GpuGeometryUploadPlan> plans)
      throws GpuException {
    Objects.requireNonNull(plans, "plans");
    if (plans.isEmpty()) {
      throw new IllegalArgumentException("plans must not be empty");
    }
    ensureOpen();
    if (mode == UploadPathMode.SIMPLE) {
      throw new IllegalStateException("Deferred submit is unavailable in SIMPLE mode");
    }
    if (pendingSubmissions.peek() != null) {
      throw new IllegalStateException(
          "Deferred upload already in flight; call completeDeferredBatch or drainDeferredSubmissions first");
    }

    ArrayList<VulkanUploadValidator.PreparedPlan> preparedPlans = new ArrayList<>(plans.size());
    ArrayList<PlanSizing> planSizings = new ArrayList<>(plans.size());
    long totalBytes = 0L;
    long estimatedBytes = 0L;
    for (GpuGeometryUploadPlan plan : plans) {
      PlanSizing sizing = PlanSizing.from(plan);
      planSizings.add(sizing);
      totalBytes += sizing.totalBytes();
      estimatedBytes += sizing.estimatedStagingBytes();
    }
    long submissionId = nextSubmissionId.getAndIncrement();
    try (MemoryStack stack = MemoryStack.stackPush()) {
      if (estimatedBytes > Integer.MAX_VALUE) {
        throw new GpuException(
            GpuErrorCode.BACKEND_INIT_FAILED,
            "Deferred upload batch too large for staging arena capacity tracking: " + estimatedBytes,
            false);
      }
      uploadArena.reserveForBatch(stack, (int) estimatedBytes);
      uploadArena.reset();
      for (PlanSizing sizing : planSizings) {
        preparedPlans.add(preparePlanForBatch(stack, sizing));
      }
      validator.validateCopyOps(preparedPlans, submissionId);
      DeferredUploadBatch result = new DeferredUploadBatch(submissionId, preparedPlans.size(), totalBytes);
      submitCopies(stack, preparedPlans, submissionId, totalBytes);
      return result;
    } catch (Throwable t) {
      if (pendingSubmissions.peek() == null) preparedPlans.forEach(VulkanUploadValidator.PreparedPlan::discard);
      if (t instanceof GpuException gpuException) {
        throw gpuException;
      }
      throw new GpuException(
          GpuErrorCode.BACKEND_INIT_FAILED,
          "Deferred upload submit failed: " + t.getMessage(),
          t,
          false);
    }
  }

  public synchronized List<GpuMeshResource> completeDeferredBatch(
      DeferredUploadBatch batch, long timeoutNanos) throws GpuException {
    Objects.requireNonNull(batch, "batch");
    if (pendingSubmissions.peek() == null) {
      throw new IllegalStateException("No deferred upload submission is pending");
    }
    PendingSubmission pending = pendingSubmissions.peek();
    if (pending.submissionId != batch.submissionId()) {
      throw new IllegalArgumentException(
          "batch submissionId="
              + batch.submissionId()
              + " does not match pending submissionId="
              + pending.submissionId);
    }
    return resources(awaitPending(timeoutNanos));
  }

  public synchronized List<GpuMeshResource> tryCollectDeferredBatch() throws GpuException {
    PendingSubmission batch = pendingSubmissions.collect(fence -> {
      int status = syncOps.fenceStatus(fence);
      if (status == VK_NOT_READY) return false;
      if (status != VK_SUCCESS) throw vkFailure.apply("vkGetFenceStatus(upload-batch)", status);
      return true;
    });
    return batch == null ? List.of() : resources(batch);
  }

  public synchronized List<GpuMeshResource> drainDeferredSubmissions() throws GpuException {
    var batch = awaitPending(DEFAULT_FENCE_WAIT_NANOS);
    return batch == null ? List.of() : resources(batch);
  }

  private PendingSubmission awaitPending(long timeout) throws GpuException {
    return pendingSubmissions.collect(fence -> {
      syncOps.waitFenceOrThrow(fence, timeout);
      return true;
    });
  }

  public synchronized int pendingSubmissionCount() {
    return pendingSubmissions.peek() == null ? 0 : 1;
  }

  public UploadPathMode mode() { return mode; }

  private void ensureOpen() {
    if (closed) throw new IllegalStateException("Upload executor is closed");
  }

  @Override public synchronized void close() {
    if (closed) return;
    PendingSubmission pending;
    try {
      pending = awaitPending(DEFAULT_FENCE_WAIT_NANOS);
    } catch (GpuException e) {
      // The caller can retry close or collect this batch when the driver signals completion.
      throw new IllegalStateException("Upload is still pending", e);
    }
    if (pending != null) {
      pending.preparedPlans().forEach(VulkanUploadValidator.PreparedPlan::discard);
    }
    if (deviceBufferPool != null) deviceBufferPool.close();
    if (uploadArena != null) uploadArena.close();
    closed = true;
  }

  private void retireSubmission(PendingSubmission pending) {
    syncOps.destroyFenceQuietly(pending.fenceHandle());
    syncOps.freeCommandBufferQuietly(pending.commandBufferHandle());
    uploadArena.retireSubmission(pending.submissionId());
  }

  private List<GpuMeshResource> resources(PendingSubmission pending) {
    var resources = new ArrayList<GpuMeshResource>(pending.planCount());
    for (var prepared : pending.preparedPlans()) {
      var vertex = prepared.vertexBuffer() == null ? null : consumerBuffer(prepared.vertexBuffer(), GpuBufferUsage.VERTEX);
      var index = prepared.indexBuffer() == null ? null : consumerBuffer(prepared.indexBuffer(), GpuBufferUsage.INDEX);
      resources.add(new GpuMeshResource(vertex, index,
          prepared.plan().vertexLayout(), prepared.plan().indexType(), prepared.plan().submeshes()));
    }
    return List.copyOf(resources);
  }

  private GpuMeshResource uploadSimple(GpuGeometryUploadPlan plan) throws GpuException {
    Objects.requireNonNull(plan, "plan");
    if (!plan.vertexData().hasRemaining()) {
      return new GpuMeshResource(null, null, plan.vertexLayout(), plan.indexType(), plan.submeshes());
    }

    VulkanGpuBuffer vertexBuffer = null;
    VulkanGpuBuffer indexBuffer = null;
    try (MemoryStack stack = MemoryStack.stackPush()) {
      ByteBuffer vertexBytes = plan.vertexData();
      VulkanBufferAlloc vertexAlloc =
          VulkanBufferOps.createDeviceLocalBufferWithStaging(
              device,
              physicalDevice,
              commandPool,
              graphicsQueue,
              stack,
              vertexBytes,
              toVkBufferUsage(GpuBufferUsage.VERTEX),
              vkFailure);
      vertexBuffer =
          new VulkanGpuBuffer(
              device,
              vertexAlloc.buffer(),
              vertexAlloc.memory(),
              vertexBytes.remaining(),
              GpuBufferUsage.VERTEX,
              GpuMemoryLocation.DEVICE_LOCAL);

      if (plan.indexData() != null && plan.indexData().hasRemaining()) {
        ByteBuffer indexBytes = plan.indexData();
        VulkanBufferAlloc indexAlloc =
            VulkanBufferOps.createDeviceLocalBufferWithStaging(
                device,
                physicalDevice,
                commandPool,
                graphicsQueue,
                stack,
                indexBytes,
                toVkBufferUsage(GpuBufferUsage.INDEX),
                vkFailure);
        indexBuffer =
            new VulkanGpuBuffer(
                device,
                indexAlloc.buffer(),
                indexAlloc.memory(),
                indexBytes.remaining(),
                GpuBufferUsage.INDEX,
                GpuMemoryLocation.DEVICE_LOCAL);
      }

      return new GpuMeshResource(
          vertexBuffer, indexBuffer, plan.vertexLayout(), plan.indexType(), plan.submeshes());
    } catch (Throwable t) {
      closeQuietly(indexBuffer);
      closeQuietly(vertexBuffer);
      if (t instanceof GpuException gpuException) {
        throw gpuException;
      }
      throw new GpuException(
          GpuErrorCode.BACKEND_INIT_FAILED, "Geometry upload failed: " + t.getMessage(), t, false);
    }
  }

  private VulkanUploadValidator.PreparedPlan preparePlanForBatch(
      MemoryStack stack, PlanSizing sizing) throws GpuException {
    GpuGeometryUploadPlan plan = sizing.plan;
    if (sizing.vertexBytes == 0) {
      return new VulkanUploadValidator.PreparedPlan(plan, null, null, null, null);
    }
    var vertexSlice = uploadArena.stage(stack, plan.vertexData(), 16);
    var indexSlice = sizing.hasIndexData ? uploadArena.stage(stack, plan.indexData(), 16) : null;
    var vertex = acquireUploadBuffer(stack, sizing.vertexBytes, GpuBufferUsage.VERTEX);
    VulkanDeviceLocalBufferPool.Lease index = null;
    try {
      VulkanUploadValidator.CopyOp indexCopy = null;
      if (indexSlice != null) {
        index = acquireUploadBuffer(stack, sizing.indexBytes, GpuBufferUsage.INDEX);
        indexCopy = stagedCopy(indexSlice, index);
      }
      return new VulkanUploadValidator.PreparedPlan(plan, vertex, index, stagedCopy(vertexSlice, vertex), indexCopy);
    } catch (GpuException | RuntimeException failure) {
      if (index != null) index.releaseUndelivered();
      vertex.releaseUndelivered();
      throw failure;
    }
  }

  private VulkanDeviceLocalBufferPool.Lease acquireUploadBuffer(MemoryStack stack, int bytes, GpuBufferUsage usage) throws GpuException {
    return deviceBufferPool.acquire(stack, bytes, toVkBufferUsage(usage) | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  }

  private VulkanGpuBuffer consumerBuffer(VulkanDeviceLocalBufferPool.Lease lease, GpuBufferUsage usage) {
    return new VulkanGpuBuffer(device, lease.bufferHandle(), lease.memoryHandle(), lease.requestedSizeBytes(),
        usage, GpuMemoryLocation.DEVICE_LOCAL, lease.releaseAction());
  }

  private static VulkanUploadValidator.CopyOp stagedCopy(VulkanUploadArena.Slice slice, VulkanDeviceLocalBufferPool.Lease dest) {
    return new VulkanUploadValidator.CopyOp(slice.stagingBuffer(), slice.offsetBytes(), dest.bufferHandle(), 0, slice.sizeBytes());
  }

  private void submitCopies(
      MemoryStack stack, List<VulkanUploadValidator.PreparedPlan> preparedPlans, long submissionId, long totalBytes) throws GpuException {
    VkCommandBufferAllocateInfo allocInfo =
        VkCommandBufferAllocateInfo.calloc(stack)
            .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
            .commandPool(commandPool)
            .level(VK_COMMAND_BUFFER_LEVEL_PRIMARY)
            .commandBufferCount(1);
    var pCommandBuffer = stack.mallocPointer(1);
    int allocResult = vkAllocateCommandBuffers(device, allocInfo, pCommandBuffer);
    if (allocResult != VK_SUCCESS) {
      throw new GpuException(
          GpuErrorCode.BACKEND_INIT_FAILED,
          "vkAllocateCommandBuffers(upload-batch) failed: " + allocResult,
          false);
    }
    long commandBufferHandle = pCommandBuffer.get(0);
    VkCommandBuffer commandBuffer = new VkCommandBuffer(commandBufferHandle, device);

    VkCommandBufferBeginInfo beginInfo =
        VkCommandBufferBeginInfo.calloc(stack)
            .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
            .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
    int beginResult = vkBeginCommandBuffer(commandBuffer, beginInfo);
    if (beginResult != VK_SUCCESS) {
      syncOps.freeCommandBufferQuietly(commandBufferHandle);
      throw vkFailure.apply("vkBeginCommandBuffer(upload-batch)", beginResult);
    }

    VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
    for (VulkanUploadValidator.PreparedPlan preparedPlan : preparedPlans) {
      if (preparedPlan.vertexCopy() == null) continue;
      recordCopy(commandBuffer, copyRegion, preparedPlan.vertexCopy());
      if (preparedPlan.indexCopy() != null) {
        recordCopy(commandBuffer, copyRegion, preparedPlan.indexCopy());
      }
    }
    int endResult = vkEndCommandBuffer(commandBuffer);
    if (endResult != VK_SUCCESS) {
      syncOps.freeCommandBufferQuietly(commandBufferHandle);
      throw vkFailure.apply("vkEndCommandBuffer(upload-batch)", endResult);
    }

    long fenceHandle;
    try {
      fenceHandle = createFence(stack, false);
    } catch (GpuException failure) {
      syncOps.freeCommandBufferQuietly(commandBufferHandle);
      throw failure;
    }
    VkSubmitInfo submitInfo =
        VkSubmitInfo.calloc(stack)
            .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
            .pCommandBuffers(stack.pointers(commandBuffer.address()));
    var pending = new PendingSubmission(submissionId, commandBufferHandle, fenceHandle, preparedPlans, totalBytes);
    uploadArena.markSubmissionInFlight(submissionId);
    int submitResult = vkQueueSubmit(graphicsQueue, submitInfo, fenceHandle);
    if (submitResult != VK_SUCCESS) {
      uploadArena.retireSubmission(submissionId);
      syncOps.destroyFenceQuietly(fenceHandle);
      syncOps.freeCommandBufferQuietly(commandBufferHandle);
      throw vkFailure.apply("vkQueueSubmit(upload-batch)", submitResult);
    }

    pendingSubmissions.add(pending);
  }

  private long createFence(MemoryStack stack, boolean signaled) throws GpuException {
    VkFenceCreateInfo fenceInfo =
        VkFenceCreateInfo.calloc(stack)
            .sType(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
            .flags(signaled ? VK_FENCE_CREATE_SIGNALED_BIT : 0);
    var pFence = stack.longs(VK_NULL_HANDLE);
    int createResult = vkCreateFence(device, fenceInfo, null, pFence);
    if (createResult != VK_SUCCESS || pFence.get(0) == VK_NULL_HANDLE) {
      throw vkFailure.apply("vkCreateFence(upload-batch)", createResult);
    }
    return pFence.get(0);
  }

  private static void recordCopy(
      VkCommandBuffer commandBuffer, VkBufferCopy.Buffer copyRegion,
      VulkanUploadValidator.CopyOp copy) {
    copyRegion
        .get(0)
        .srcOffset(copy.srcOffsetBytes())
        .dstOffset(copy.dstOffsetBytes())
        .size(copy.sizeBytes());
    vkCmdCopyBuffer(commandBuffer, copy.srcBuffer(), copy.dstBuffer(), copyRegion);
  }

  static int toVkBufferUsage(GpuBufferUsage usage) {
    return switch (usage) {
      case VERTEX -> VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
      case INDEX -> VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
      case INDIRECT -> VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
      case STORAGE -> VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      case TRANSFER_SRC -> VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
      case TRANSFER_DST -> VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    };
  }

  static int toVkMemoryProperties(GpuMemoryLocation location) {
    return switch (location) {
      case DEVICE_LOCAL -> VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
      case HOST_VISIBLE -> VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    };
  }

  private static void closeQuietly(VulkanGpuBuffer buffer) {
    if (buffer == null) {
      return;
    }
    try {
      buffer.close();
    } catch (RuntimeException ignored) {
      // Preserve original failure in upload path.
    }
  }

  private static VulkanUploadArena createUploadArena(VkDevice device, VkPhysicalDevice physicalDevice) {
    try {
      return new VulkanUploadArena(device, physicalDevice, 8 * 1024 * 1024);
    } catch (GpuException e) {
      throw new IllegalStateException("Failed to initialize Vulkan upload arena", e);
    }
  }

  public record DeferredUploadBatch(long submissionId, int planCount, long totalBytes) {}

  @FunctionalInterface
  interface FenceCheck { boolean completed(long fence) throws GpuException; }

  /** The single in-flight batch owns the upload arena until its fence reports success. */
  static final class PendingUploads {
    private final Consumer<PendingSubmission> retire;
    private PendingSubmission batch;
    PendingUploads(Consumer<PendingSubmission> retire) { this.retire = retire; }
    PendingSubmission peek() { return batch; }
    void add(PendingSubmission submission) {
      if (batch != null) throw new IllegalStateException("Upload still pending");
      batch = submission;
    }
    PendingSubmission collect(FenceCheck check) throws GpuException {
      if (batch == null || !check.completed(batch.fenceHandle())) return null;
      var completed = batch;
      retire.accept(completed);
      batch = null;
      return completed;
    }
  }

  record PendingSubmission(
      long submissionId,
      long commandBufferHandle,
      long fenceHandle,
      List<VulkanUploadValidator.PreparedPlan> preparedPlans,
      long totalBytes) {
    int planCount() {
      return preparedPlans.size();
    }
  }

  private record PlanSizing(
      GpuGeometryUploadPlan plan,
      int vertexBytes,
      int indexBytes,
      boolean hasIndexData,
      long estimatedStagingBytes) {
    private static PlanSizing from(GpuGeometryUploadPlan plan) {
      int vertexBytes = plan.vertexData().remaining();
      ByteBuffer indexData = plan.indexData();
      boolean hasIndexData = indexData != null && indexData.hasRemaining();
      int indexBytes = hasIndexData ? indexData.remaining() : 0;
      long chunkPadding = hasIndexData ? 32L : 16L;
      return new PlanSizing(plan, vertexBytes, indexBytes, hasIndexData, vertexBytes + indexBytes + chunkPadding);
    }

    private long totalBytes() {
      return (long) vertexBytes + indexBytes;
    }
  }
}
