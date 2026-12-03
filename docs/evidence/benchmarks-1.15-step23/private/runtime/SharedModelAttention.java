package org.dynamisengine.gpu.primitives;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.dynamisengine.gpu.api.compute.*;

/** Test-only adapter to the exact same two attention arms as the primitive trial. */
public final class SharedModelAttention implements AutoCloseable {
    private final GpuDevice device;
    private final AttentionF16 flash;
    private final GpuBuffer transposed, prefixOut, lse;
    private final GpuComputePipeline move, merge;

    public SharedModelAttention(GpuDevice device, Path source) throws Exception {
        this.device = device;
        var bundle = new KernelBundle("step22.model.sharedprefix", "1", Map.of(Backend.METAL,
                new KernelBundle.Executable(KernelBundle.Format.MSL_SOURCE, Files.readAllBytes(source))));
        flash = AttentionF16.create(device, Precision.FP32);
        transposed = SharedPrefixProbe.alloc(device, 4L * 4096 * 2);
        prefixOut = SharedPrefixProbe.alloc(device, 4L * 4096 * 4);
        lse = SharedPrefixProbe.alloc(device, 4L * 32 * 4);
        move = SharedPrefixProbe.pipe(device, bundle, "transpose_queries", 128, Access.READ, Access.WRITE);
        merge = SharedPrefixProbe.pipe(device, bundle, "merge_private", 32, Access.READ, Access.READ,
                Access.READ, Access.READ, Access.READ, Access.READ, Access.WRITE);
    }

    public void encode(GpuCommandEncoder encoder, AttentionF16 stock, GpuBuffer q, GpuBuffer out,
            PagedKvCache cache, PagedKvCache.Sequence prefix, List<PagedKvCache.Sequence> sessions,
            int layer, boolean candidate) {
        var fixture = new SharedPrefixProbe.Fixture(device, stock, flash, cache, prefix, sessions,
                true, q, out, transposed, prefixOut, lse, move, merge);
        try {
            fixture.encode(encoder, layer, candidate);
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException("Shared-prefix fixture failed", e);
        }
    }

    public void close() {
        merge.close(); move.close(); lse.close(); prefixOut.close(); transposed.close(); flash.close();
    }
}
