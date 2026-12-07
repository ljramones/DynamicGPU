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
    private GpuBuffer taps, transfer, intermediate, state, partial;

    private GpuMipGenerator(GpuDevice device, MipPlan plan) {
        this.device = device;
        this.plan = plan;
        this.tables = new MipTables(plan);
        weighted = plan.settings().alphaWeighted() && plan.format().hasAlpha() && !plan.settings().normalMap();
    }

    /** Builds the released CPU plan, uploads its tables, and allocates device levels for LDR processing. */
    public static GpuMipGenerator create(GpuDevice device, int width, int height, PixelFormat format,
            ColorSpace space, MipSettings settings) {
        if (!device.capabilities().dataTypes().contains(GpuCapabilities.INT64))
            throw new ComputeException(ComputeException.Code.UNSUPPORTED, "LDR mip generation requires INT64");
        Checks.u32((long) width * height, "pixel count");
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
    public GpuBuffer level(int index) { return levels.get(index); }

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

    @Override public void close() {
        pipelines.values().forEach(GpuComputePipeline::close);
        owned.reversed().forEach(GpuBuffer::close);
    }
}
