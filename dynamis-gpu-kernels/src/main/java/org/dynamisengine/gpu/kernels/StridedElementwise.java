package org.dynamisengine.gpu.kernels;

import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.KernelLibrary;
import org.dynamisengine.gpu.api.compute.kit.Checks;
import org.dynamisengine.gpu.api.compute.kit.Grid;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.gpu.api.compute.kit.PipelineSet;
import org.dynamisengine.gpu.api.compute.kit.StridedView;

/** Records specialized FP32 strided unary and binary kernels using the standard elementwise ABI. */
public abstract class StridedElementwise<U extends Enum<U>, B extends Enum<B>> implements AutoCloseable {
    private static final int THREADS = 256;
    private final GpuDevice device;
    private final Map<U, PipelineSet> unary;
    private final Map<B, PipelineSet> binary;
    private final ParameterLayout unaryLayout;
    private final ParameterLayout binaryLayout;
    private final DebugChecks debug;
    private boolean closed;

    private final KernelLibrary kernels;
    private final String unaryKernel, binaryKernel;
    private final Set<String> unaryFeatures;

    protected StridedElementwise(GpuDevice device, KernelLibrary kernels,
                                String unaryKernel, String binaryKernel, Class<U> unaryType, Class<B> binaryType) {
        this(device, kernels, unaryKernel, binaryKernel, unaryType, binaryType, Set.of());
    }

    protected StridedElementwise(GpuDevice device, KernelLibrary kernels, String unaryKernel, String binaryKernel,
                                 Class<U> unaryType, Class<B> binaryType, Set<String> unaryFeatures) {
        this.unaryFeatures = unaryFeatures;
        this.device = Checks.notNull(device, "device");
        this.debug = new DebugChecks(device);
        this.kernels = kernels;
        this.unaryKernel = unaryKernel;
        this.binaryKernel = binaryKernel;
        unary = new EnumMap<>(unaryType);
        binary = new EnumMap<>(binaryType);
        unaryLayout = ParameterLayout.of(kernels, unaryKernel);
        binaryLayout = ParameterLayout.of(kernels, binaryKernel);
    }

    private GpuComputePipeline unaryPipeline(U op) {
        if (closed) throw new IllegalStateException("closed");
        return unary.computeIfAbsent(op, o -> PipelineSet.compile(device, List.of(kernels.pipeline(unaryKernel,
                List.of(Access.READ, Access.WRITE, Access.READ_WRITE), Set.of(GpuCapabilities.FP32), unaryFeatures,
                debug.constants(Map.of("OP", o.ordinal())))))).get(0);
    }

    private GpuComputePipeline binaryPipeline(B op) {
        if (closed) throw new IllegalStateException("closed");
        return binary.computeIfAbsent(op, o -> PipelineSet.compile(device, List.of(kernels.pipeline(binaryKernel,
                List.of(Access.READ, Access.READ, Access.WRITE, Access.READ_WRITE), Set.of(GpuCapabilities.FP32), Set.of(),
                debug.constants(Map.of("OP", o.ordinal())))))).get(0);
    }

    /** Records {@code y = op(x)}, x broadcasting to y's shape. */
    public GpuCommandEncoder unary(GpuCommandEncoder encoder, U op, GpuBuffer x, StridedView xv, GpuBuffer y, StridedView yv) {
        Checks.notNull(op, "op");
        var y4 = yv.withRank(4);
        var x4 = Views.broadcast(xv, y4, "x");
        xv.check(x, 4, "x");
        yv.checkWritable(y, 4, "y");
        long count = Checks.u32(y4.elements(), "element count");
        if (count == 0) return encoder;
        var grid = Grid.forThreads(device.capabilities(), count, THREADS);
        byte[] params = unaryLayout.block().u32("count", count).u32("gridX", grid.gridX()).u32("xLength", DebugChecks.length(x))
                .u32("yLength", DebugChecks.length(y)).view("x", x4).view("y", y4).bytes();
        var pipeline = unaryPipeline(op);
        debug.before(encoder);
        encoder.dispatch(pipeline, Map.of(0, x, 1, y, 2, debug.buffer()), params, grid.groups(), "elementwise." + op.name().toLowerCase(java.util.Locale.ROOT));
        debug.after(encoder);
        return encoder;
    }

    /** Records {@code y = op(a, b)}, a and b broadcasting to y's shape. */
    public GpuCommandEncoder binary(GpuCommandEncoder encoder, B op, GpuBuffer a, StridedView av, GpuBuffer b, StridedView bv,
            GpuBuffer y, StridedView yv) {
        Checks.notNull(op, "op");
        var y4 = yv.withRank(4);
        var a4 = Views.broadcast(av, y4, "a");
        var b4 = Views.broadcast(bv, y4, "b");
        av.check(a, 4, "a");
        bv.check(b, 4, "b");
        yv.checkWritable(y, 4, "y");
        long count = Checks.u32(y4.elements(), "element count");
        if (count == 0) return encoder;
        var grid = Grid.forThreads(device.capabilities(), count, THREADS);
        byte[] params = binaryLayout.block().u32("count", count).u32("gridX", grid.gridX()).u32("aLength", DebugChecks.length(a))
                .u32("bLength", DebugChecks.length(b)).u32("yLength", DebugChecks.length(y)).view("a", a4).view("b", b4)
                .view("y", y4).bytes();
        var pipeline = binaryPipeline(op);
        debug.before(encoder);
        encoder.dispatch(pipeline, Map.of(0, a, 1, b, 2, y, 3, debug.buffer()), params, grid.groups(), "elementwise." + op.name().toLowerCase(java.util.Locale.ROOT));
        debug.after(encoder);
        return encoder;
    }

    @Override public void close() {
        if (closed) return;
        closed = true;
        List<AutoCloseable> all = new java.util.ArrayList<>(unary.values());
        all.addAll(binary.values());
        all.add(debug);
        PipelineSet.closeAll(all.toArray(new AutoCloseable[0]));
    }
}
