package org.dynamisengine.gpu.primitives;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.*;

public final class Step19AbiSmoke {
    public static void main(String[] args) {
        var kernels = GemmF16.KERNELS;
        String ordinary = "attn_decode_wave_128", exact = ordinary + "_full256";
        boolean expect = Boolean.parseBoolean(args[0]);
        if (kernels.kernels().contains(exact) != expect) throw new AssertionError("unexpected kernel set");
        if (expect) {
            var types = Set.of(GpuCapabilities.FP32);
            var features = Set.of(GpuCapabilities.SUBGROUP_ARITHMETIC);
            var accesses = List.of(Access.READ, Access.READ, Access.READ, Access.WRITE, Access.READ_WRITE, Access.READ, Access.READ);
            var constants = Map.<String, Object>of("ROW_TIER", 4, "USE_LENGTHS", 0);
            var a = kernels.pipeline(ordinary, accesses, types, features, constants);
            var b = kernels.pipeline(exact, accesses, types, features, constants);
            if (!a.layout().equals(b.layout()) || !a.localSize().equals(b.localSize())
                    || !a.specialization().equals(b.specialization()) || !kernels.parameterOffsets(ordinary).equals(kernels.parameterOffsets(exact))
                    || !kernels.parameterTypes(ordinary).equals(kernels.parameterTypes(exact)) || !kernels.buffers(ordinary).equals(kernels.buffers(exact))
                    || !a.kernel().executables().keySet().equals(b.kernel().executables().keySet()))
                throw new AssertionError("decode ABI changed");
            long bytes = kernels.groupSharedBytes(exact), baseline = kernels.groupSharedBytes(ordinary);
            if (bytes != baseline || bytes <= 0 || bytes > AttentionF16.groupBytes(128)) throw new AssertionError("shared storage " + bytes + "/" + baseline);
            System.out.println("ABI OK buffers=" + kernels.buffers(exact) + " params=" + kernels.parameterBytes(exact) + " constants=" + b.specialization()
                + " shared=" + bytes + " metal=" + b.kernel().executable(Backend.METAL).identity() + " vulkan=" + b.kernel().executable(Backend.VULKAN).identity());
        }
        System.out.println("origin=" + AttentionF16.class.getProtectionDomain().getCodeSource().getLocation() + " hash=" + kernels.sourceHash());
    }
}
