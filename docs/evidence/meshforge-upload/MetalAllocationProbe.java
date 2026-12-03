import java.nio.ByteBuffer;
import java.util.*;
import org.dynamisengine.gpu.api.layout.*;
import org.dynamisengine.gpu.api.upload.GpuGeometryUploadPlan;
import org.dynamisengine.gpu.metal.*;

public class MetalAllocationProbe {
    public static void main(String[] args) throws Exception {
        var adapter = new MetalProvider().adapters().getFirst();
        try (var device = adapter.open()) {
            var executor = new MetalGpuUploadExecutor(device);
            try {
                for (int bytes : new int[]{1 << 20, 16 << 20, (16 << 20) + 256, 19_874_880}) {
                    var layout = new VertexLayout(16, List.of(new VertexAttribute(0, 0, VertexFormat.FLOAT4)));
                    var plan = new GpuGeometryUploadPlan(ByteBuffer.allocate(bytes), ByteBuffer.allocate(4_945_428), layout,
                            IndexType.UINT32, List.of(new SubmeshRange(0, 3, 0)));
                    for (int i = 0; i < 12; i++) try (var mesh = executor.upload(plan)) { }
                    long blocks = device.memoryStats().blockAllocations();
                    long[] times = new long[40];
                    for (int i = 0; i < times.length; i++) {
                        long start = System.nanoTime();
                        try (var mesh = executor.upload(plan)) { times[i] = System.nanoTime() - start; }
                    }
                    Arrays.sort(times);
                    System.out.printf("%s,%d,%d,%d,%.3f%n", args[0], bytes, times.length,
                        device.memoryStats().blockAllocations() - blocks, (times[19] + times[20]) / 2e6);
                }
            } finally {
                if ((Object) executor instanceof AutoCloseable c) c.close();
            }
        }
    }
}
