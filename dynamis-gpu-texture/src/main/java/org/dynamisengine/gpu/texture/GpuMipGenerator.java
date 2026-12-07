package org.dynamisengine.gpu.texture;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.SegmentAllocator;
import java.util.*;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract;
import org.dynamisengine.gpu.api.compute.kit.Checks;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.texture.image.*;
import org.dynamisengine.texture.mip.*;

/** Reusable device storage, tap tables and pipelines for a single texture shape and mip policy.
 * Use on the device owner thread. A subsequent generation overwrites this object's levels. */
public final class GpuMipGenerator implements AutoCloseable {
    /** The fixed-order integer contract for base conversion, filtering, normals and coverage as one chain. */
    public static final AccuracyContract CONTRACT = new AccuracyContract("LDR mip generation", List.of("LDR texels"),
            "signed Q24 products in int64", "linear RGBA32_Q24", AccuracyContract.Order.FIXED,
            AccuracyContract.Bound.exact(), "MipGenerator.generate");
    /** Fixed-order conversion of a Q24 level to packed eight-bit codes. */
    public static final AccuracyContract QUANTIZE_CONTRACT = quantizationContract("Quantize.to8");
    /** Fixed-order RGBA8 conversion with alpha thresholded before rounding. */
    public static final AccuracyContract CUTOUT_CONTRACT = quantizationContract("Quantize.toCutoutRgba8");

    private static AccuracyContract quantizationContract(String reference) {
        return new AccuracyContract("Mip quantization", List.of("RGBA32_Q24"), "integer", "8-bit components",
                AccuracyContract.Order.FIXED, AccuracyContract.Bound.exact(), reference);
    }

    /** Requested processing range. Binary32 source storage can carry LDR samples. */
    public enum DynamicRange { LDR, HDR }

    private static final KernelLibrary LIB = KernelLibrary.load(GpuMipGenerator.class, "kernels", "kernels.properties",
            "dynamisgpu.texture.");
    private final GpuDevice device;
    private final MipPlan plan;
    private final MipTables tables;
    private final List<GpuBuffer> owned = new ArrayList<>();
    private final List<GpuBuffer> levels = new ArrayList<>();
    private final Map<String, GpuComputePipeline> pipelines = new HashMap<>();
    private final Map<String, ParameterLayout> layouts = new HashMap<>();
    private final boolean weighted;
    private boolean closed;
    private GpuBuffer taps, transfer, thresholds, intermediate, state, partial;

    private GpuMipGenerator(GpuDevice device, MipPlan plan) {
        this.device = device;
        this.plan = plan;
        this.tables = new MipTables(plan);
        weighted = plan.settings().alphaWeighted() && plan.format().hasAlpha() && !plan.settings().normalMap();
    }

    /** Builds the released CPU plan, uploads its tables, and allocates device levels for LDR processing. */
    public static GpuMipGenerator create(GpuDevice device, int width, int height, PixelFormat format,
            ColorSpace space, MipSettings settings) {
        return create(device, width, height, format, space, settings, DynamicRange.LDR);
    }

    /** Creates a generator for an explicit processing range. HDR awaits DynamisTexture M3. */
    public static GpuMipGenerator create(GpuDevice device, int width, int height, PixelFormat format,
            ColorSpace space, MipSettings settings, DynamicRange range) {
        if (Objects.requireNonNull(range) == DynamicRange.HDR)
            throw new UnsupportedOperationException("HDR mip generation is reserved for DynamisTexture M3");
        if (!device.capabilities().dataTypes().contains(GpuCapabilities.INT64))
            throw new ComputeException(ComputeException.Code.UNSUPPORTED, "LDR mip generation requires INT64");
        if (width > 0 && height > 0 && !format.isSigned()) Checks.u32((long) width * height, "pixel count");
        var result = new GpuMipGenerator(device, MipGenerator.plan(width, height, format, space, settings));
        try {
            result.allocate();
            return result;
        } catch (RuntimeException | Error e) {
            result.close();
            throw e;
        }
    }

    /** Returns the immutable host plan that supplied all filter rows and transfer tables. */
    public MipPlan plan() { return plan; }

    /** Borrows the given level's tightly packed linear RGBA32_Q24 storage until this generator closes. */
    public GpuBuffer level(int index) {
        requireOpen();
        return levels.get(index);
    }

    private void requireOpen() {
        if (closed) throw new IllegalStateException("mip generator is closed");
    }

    private GpuBuffer own(GpuBuffer buffer) { owned.add(buffer); return buffer; }

    private GpuBuffer table(MemorySegment values) {
        var b = own(MipBuffers.shared(device, values.byteSize(), BufferUsage.MAP_WRITE));
        MipBuffers.transfer(b, 0, values, Access.WRITE);
        return b;
    }

    private GpuBuffer scratch(long bytes) {
        return own(device.allocate(new BufferDescriptor(bytes, Set.of(BufferUsage.STORAGE,
                BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE, "texture")));
    }

    private void allocate() {
        taps = table(MemorySegment.ofArray(tables.taps.array()));
        transfer = table(MipTables.littleEndian(plan.format().bytesPerChannel() == 1 ?
                plan.srgb8ToLinear() : plan.srgb16ToLinear()));
        thresholds = table(MipTables.littleEndian(plan.srgb8Thresholds()));
        for (var shape : plan.levels()) {
            levels.add(own(MipBuffers.shared(device, pixels(shape) * 16, BufferUsage.MAP_READ)));
        }
        if (levels.size() > 1) {
            long n = (long) plan.levels().get(1).width() * plan.levels().getFirst().height();
            intermediate = scratch(n * (weighted ? 32 : 16));
            if (plan.threshold() >= 0) {
                state = scratch(20);
                partial = scratch(256 * 4);
            }
        }
    }

    private static long pixels(MipPlan.Level level) { return (long) level.width() * level.height(); }

    private static Dimensions grid(long count) {
        long groups = Math.ceilDiv(count, 64L);
        return new Dimensions((int) Math.min(groups, 1024), Math.toIntExact(Math.ceilDiv(groups, 1024)), 1);
    }

    private ParameterLayout.Block params(String name) {
        return layouts.computeIfAbsent(name, k -> ParameterLayout.of(LIB, k)).block();
    }

    private void dispatch(GpuCommandEncoder e, String name, Dimensions groups, ParameterLayout.Block params,
            Access lastAccess, GpuBuffer... buffers) {
        var pipeline = pipelines.computeIfAbsent(name, k -> {
            var access = new ArrayList<>(Collections.nCopies(buffers.length, Access.READ));
            access.set(access.size()-1, lastAccess);
            return device.pipeline(LIB.pipeline(k, access, Set.of(GpuCapabilities.INT32, GpuCapabilities.INT64), Set.of()));
        });
        var bindings = new HashMap<Integer,GpuBuffer>();
        for (int i = 0; i < buffers.length; ++i) bindings.put(i, buffers[i]);
        e.dispatch(pipeline, bindings, params.bytes(), groups, name);
    }

    /** Records the whole chain from a tightly packed, word-padded device source in the plan's format. */
    public GpuCommandEncoder encodeGenerate(GpuCommandEncoder e, GpuBuffer source) {
        requireOpen();
        var base = plan.levels().getFirst();
        long n = pixels(base);
        Checks.range(source, 0, Math.ceilDiv(n * plan.format().bytesPerPixel(), 4L), 4, "source");
        var baseParams = params("mip_base").u32("count", n).u32("channels", plan.format().channels())
                .u32("bytes", plan.format().bytesPerChannel()).bool("binary32", plan.format().isFloat())
                .bool("srgb", plan.colorSpace() == ColorSpace.SRGB && !plan.settings().normalMap())
                .bool("normal", plan.settings().normalMap());
        dispatch(e, "mip_base", grid(n), baseParams, Access.WRITE, source, transfer, level(0));
        for (int i = 1; i < levels.size(); i++) {
            var prev = plan.levels().get(i-1);
            var shape = plan.levels().get(i);
            long mid = (long) shape.width() * prev.height();
            filter(e, "mip_horizontal", mid, shape.width(), prev.width(), tables.horizontal[i], level(i-1), intermediate);
            filter(e, "mip_vertical", pixels(shape), shape.width(), prev.width(), tables.vertical[i], intermediate, level(i));
        }
        // Finish every raw filter pass before changing any output alpha.
        if (state != null) {
            e.fill(state, 0);
            probe(e, 0, 0);
            for (int i = 1; i < levels.size(); i++) {
                for (int probe = 1; probe <= 26; probe++) probe(e, i, probe);
                long count = pixels(plan.levels().get(i));
                dispatch(e, "mip_coverage_apply", grid(count), params("mip_coverage_apply").u32("count", count),
                        Access.READ_WRITE, state, level(i));
            }
        }
        return e;
    }

    private void filter(GpuCommandEncoder e, String name, long count, int width, int sourceWidth, int offset,
            GpuBuffer source, GpuBuffer out) {
        var args = params(name).u32("count", count).u32("width", width).u32("sourceWidth", sourceWidth)
                .u32("tableOffset", offset).bool("weighted", weighted).bool("normal", plan.settings().normalMap());
        dispatch(e, name, grid(count), args, Access.WRITE, source, taps, out);
    }

    private void probe(GpuCommandEncoder e, int level, int probe) {
        long n = pixels(plan.levels().get(level));
        int groups = (int) Math.min(256, Math.ceilDiv(n, 64));
        var count = params("mip_coverage_count").u32("count", n).u32("groups", groups)
                .u32("threshold", plan.threshold()).u32("probe", probe);
        dispatch(e, "mip_coverage_count", new Dimensions(groups,1,1), count, Access.WRITE, level(level), state, partial);
        var select = params("mip_coverage_select").u32("count", n).u32("baseCount", pixels(plan.levels().getFirst()))
                .u32("groups", groups).u32("probe", probe);
        dispatch(e, "mip_coverage_select", new Dimensions(1,1,1), select, Access.READ_WRITE, partial, state);
    }

    /** Uploads an image, including a strided view, and returns a caller-owned packed device buffer. */
    public GpuBuffer upload(Image image) {
        requireOpen();
        var base = plan.levels().getFirst();
        if (image.width() != base.width() || image.height() != base.height() || image.format() != plan.format()
                || image.colorSpace() != plan.colorSpace()) throw new IllegalArgumentException("image differs from mip plan");
        var b = MipBuffers.shared(device, pixels(base) * plan.format().bytesPerPixel(), BufferUsage.MAP_WRITE);
        try {
            MipBuffers.upload(b, image);
            return b;
        } catch (RuntimeException | Error e) {
            b.close();
            throw e;
        }
    }

    /** Reads the current device levels after the caller has awaited the producing submission. */
    public MipChain readback(SegmentAllocator allocator) {
        requireOpen();
        var images = new ArrayList<Image>();
        for (int i = 0; i < levels.size(); i++) {
            var shape = plan.levels().get(i);
            images.add(MipBuffers.read(level(i), shape.width(), shape.height(), PixelFormat.RGBA32_Q24,
                    ColorSpace.LINEAR, allocator));
        }
        return new MipChain(images, allocator);
    }

    /** Uploads, generates and reads the full chain into the supplied allocator. */
    public MipChain generate(Image image, SegmentAllocator allocator) {
        try (var source = upload(image); var e = device.encoder()) {
            encodeGenerate(e, source);
            MipBuffers.submit(device, e);
        }
        return readback(allocator);
    }

    /** Records packing one generated level to a word-padded buffer. Bytes past the image stay untouched. */
    public GpuCommandEncoder encodeQuantize(GpuCommandEncoder e, int index, PixelFormat layout, ColorSpace target,
            GpuBuffer out) {
        validateTarget(layout, target);
        return pack(e, index, layout, target, -1, out);
    }

    /** Records RGBA8 packing with a Q24 binary-alpha threshold. */
    public GpuCommandEncoder encodeQuantizeCutout(GpuCommandEncoder e, int index, ColorSpace target,
            int threshold, GpuBuffer out) {
        validateCutout(target, threshold);
        return pack(e, index, PixelFormat.RGBA8_UNORM, target, threshold, out);
    }

    private static void validateTarget(PixelFormat layout, ColorSpace target) {
        if (layout != PixelFormat.RGBA8_UNORM && layout != PixelFormat.R8_UNORM && layout != PixelFormat.RG8_UNORM
                && layout != PixelFormat.R8_SNORM && layout != PixelFormat.RG8_SNORM)
            throw new IllegalArgumentException("unsupported quantization target: " + layout);
        if (layout != PixelFormat.RGBA8_UNORM && target != ColorSpace.LINEAR)
            throw new IllegalArgumentException(layout + " requires linear transfer");
        if (target == null) throw new IllegalArgumentException("target is required");
    }

    private static void validateCutout(ColorSpace target, int threshold) {
        if (threshold < 0 || threshold > MipPlan.WEIGHT_ONE)
            throw new IllegalArgumentException("threshold outside Q24 unit interval");
        validateTarget(PixelFormat.RGBA8_UNORM, target);
    }

    private GpuCommandEncoder pack(GpuCommandEncoder e, int index, PixelFormat layout, ColorSpace target,
            int threshold, GpuBuffer out) {
        long n = pixels(plan.levels().get(index));
        long words = Math.ceilDiv(n * layout.channels(), 4);
        Checks.range(out, 0, words, 4, "quantized output");
        var args = params("mip_quantize").u32("pixels", n).u32("channels", layout.channels())
                .bool("snorm", layout.isSigned()).bool("srgb", target == ColorSpace.SRGB)
                .bool("cutout", threshold >= 0).u32("threshold", Math.max(0, threshold));
        dispatch(e, "mip_quantize", grid(words), args, Access.READ_WRITE, level(index), thresholds, out);
        return e;
    }

    /** Quantizes the current device levels and returns their tightly packed images in the supplied allocator. */
    public MipChain quantize(PixelFormat layout, ColorSpace target, SegmentAllocator allocator) {
        validateTarget(layout, target);
        return readPacked(layout, target, -1, allocator);
    }

    /** Quantizes all current levels with the given Q24 alpha threshold. */
    public MipChain quantizeCutout(ColorSpace target, int threshold, SegmentAllocator allocator) {
        validateCutout(target, threshold);
        return readPacked(PixelFormat.RGBA8_UNORM, target, threshold, allocator);
    }

    private MipChain readPacked(PixelFormat layout, ColorSpace target, int threshold, SegmentAllocator allocator) {
        requireOpen();
        var packed = new ArrayList<GpuBuffer>();
        try (var e = device.encoder()) {
            for (int i = 0; i < levels.size(); i++) {
                long size = pixels(plan.levels().get(i)) * layout.channels();
                var b = MipBuffers.shared(device, size, BufferUsage.MAP_READ);
                packed.add(b);
                pack(e, i, layout, target, threshold, b);
            }
            MipBuffers.submit(device, e);
            var images = new ArrayList<Image>();
            for (int i = 0; i < packed.size(); i++) {
                var shape = plan.levels().get(i);
                images.add(MipBuffers.read(packed.get(i), shape.width(), shape.height(), layout, target, allocator));
            }
            return new MipChain(images, allocator);
        } finally {
            packed.forEach(GpuBuffer::close);
        }
    }

    @Override public void close() {
        if (closed) return;
        closed = true;
        pipelines.values().forEach(GpuComputePipeline::close);
        owned.reversed().forEach(GpuBuffer::close);
    }
}
