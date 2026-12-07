package org.dynamisengine.gpu.texture;

import static org.junit.jupiter.api.Assertions.*;
import java.lang.foreign.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.*;
import java.util.function.LongSupplier;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.metal.MetalProvider;
import org.dynamisengine.texture.image.*;
import org.dynamisengine.texture.mip.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

/** Opt-in GT10 measurements. Run Maven under scripts/with-benchmark-lock.py. */
@EnabledIfSystemProperty(named="compute.metal.required", matches="true")
@EnabledIfSystemProperty(named="texture.benchmark", matches="true")
class MetalMipBenchmarkTest {
    private static final long ROUND_NS = 20_000_000;
    private static final long STREAM_BYTES = 1L << 30;

    private static long gpuTime(GpuDevice d, GpuCommandEncoder e) {
        try (var sub = d.queue().submit(e)) {
            assertTrue(sub.await(Duration.ofMinutes(3)));
            return sub.gpuTime().orElseThrow().toNanos();
        }
    }

    // Grow the batch if DVFS makes a measured round shorter than the calibrated duration.
    private interface Encode { void record(GpuCommandEncoder e); }
    private static double gpuMedian(GpuDevice d, String label, Encode body) {
        int repetitions;
        try (var e = d.encoder()) {
            body.record(e);
            long warm = gpuTime(d,e);
            repetitions = (int) Math.max(1, Math.ceilDiv(ROUND_NS, Math.max(1,warm)));
        }
        double[] ms = new double[5];
        for (int j = 0; j < ms.length;) {
            long ns;
            try (var e = d.encoder()) {
                for (int i = 0; i < repetitions; i++) body.record(e);
                ns = gpuTime(d,e);
            }
            if (ns < ROUND_NS) {
                repetitions = (int)Math.max(repetitions+1L, Math.ceilDiv(repetitions*ROUND_NS, Math.max(1,ns)));
            } else {
                ms[j++] = ns / (1e6 * repetitions);
            }
        }
        System.out.printf(Locale.ROOT,"rounds %s ms %s (last batch %d)%n",label,Arrays.toString(ms),repetitions);
        Arrays.sort(ms);
        return ms[2];
    }

    private static double hostMedian(String label, LongSupplier operation) {
        operation.getAsLong();
        double[] ms = new double[5];
        for (int i=0; i<5; i++) {
            long ns=0;
            int reps=0;
            while (ns < ROUND_NS) {
                ns += operation.getAsLong();
                reps++;
            }
            ms[i] = ns / (1e6 * reps);
        }
        System.out.printf(Locale.ROOT,"rounds %s ms %s%n",label,Arrays.toString(ms));
        Arrays.sort(ms);
        return ms[2];
    }

    private static double streaming(GpuDevice d) {
        int groups=4096, vectors=(int)(STREAM_BYTES/16/groups);
        var lib = KernelLibrary.load(MetalMipBenchmarkTest.class,"probes","kernels.properties","dynamisgpu.texture.test.");
        var descriptor = lib.pipeline("stream_probe",List.of(Access.READ,Access.WRITE),Set.of(GpuCapabilities.INT32),Set.of());
        try (var source = d.allocate(new BufferDescriptor(STREAM_BYTES, Set.of(BufferUsage.STORAGE,
                     BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
             var out = MipBuffers.shared(d,4L*groups,BufferUsage.MAP_READ); var pipe = d.pipeline(descriptor)) {
            try (var e = d.encoder()) {
                e.fill(source,7);
                MipBuffers.submit(d,e);
            }
            byte[] args = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(vectors).array();
            double ms = gpuMedian(d,"stream", e -> e.dispatch(pipe,Map.of(0,source,1,out),args,new Dimensions(groups,1,1)));
            try (var m = out.map(Access.READ)) {
                var sums = m.bytes().order(ByteOrder.LITTLE_ENDIAN).asIntBuffer();
                for (int i=0; i<groups; i++) assertEquals(7*4*vectors,sums.get(i));
            }
            return STREAM_BYTES / (ms * 1e6);
        }
    }

    // Matched stage-only experiment on the same input, EOTF and output layout.
    private static void baseComparison(GpuDevice d, GpuMipGenerator gpu, GpuBuffer input, int size) {
        var shipped = KernelLibrary.load(GpuMipGenerator.class,"kernels","kernels.properties","dynamisgpu.texture.");
        var tests = KernelLibrary.load(MetalMipBenchmarkTest.class,"probes","kernels.properties","dynamisgpu.texture.test.");
        int n = size*size;
        var groups = new Dimensions(1024, n / 65536, 1);
        var accesses = List.of(Access.READ,Access.READ,Access.WRITE);
        var genericArgs = org.dynamisengine.gpu.api.compute.kit.ParameterLayout.of(shipped,"mip_base").block()
                .u32("count",n).u32("channels",4).u32("bytes",1).bool("binary32",false)
                .bool("srgb",true).bool("normal",false).bytes();
        var specialArgs = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(n).array();
        try (var table = MipBuffers.shared(d,1024,BufferUsage.MAP_WRITE);
             var out = MipBuffers.shared(d,16L*n,BufferUsage.MAP_READ);
             var generic = d.pipeline(shipped.pipeline("mip_base",accesses,Set.of(GpuCapabilities.INT64),Set.of()));
             var packed = d.pipeline(tests.pipeline("rgba8_base_probe",accesses,Set.of(GpuCapabilities.INT32),Set.of()))) {
            MipBuffers.transfer(table,0,MipTables.littleEndian(gpu.plan().srgb8ToLinear()),Access.WRITE);
            var original = Map.of(0,input,1,table,2,gpu.level(0));
            var alternative = Map.of(0,input,1,table,2,out);
            double baseline = gpuMedian(d,"generic base",e -> e.dispatch(generic,original,genericArgs,groups));
            double candidate = gpuMedian(d,"packed base",e -> e.dispatch(packed,alternative,specialArgs,groups));
            try (var a = gpu.level(0).map(Access.READ); var b = out.map(Access.READ)) {
                assertEquals(-1,MemorySegment.ofBuffer(a.bytes()).mismatch(MemorySegment.ofBuffer(b.bytes())));
            }
            System.out.printf(Locale.ROOT,"GT10 base_control size=%d generic_ms=%.4f packed_ms=%.4f%n",size,baseline,candidate);
        }
    }

    private static void measure(GpuDevice d, Image source, MipSettings.Filter filter, double bandwidth) {
        int size = source.width();
        var settings = new MipSettings(filter,MipSettings.EdgeMode.CLAMP,true,OptionalDouble.empty(),false,
                Runtime.getRuntime().availableProcessors());
        String label = size+" "+filter;
        try (var gpu = GpuMipGenerator.create(d,size,size,source.format(),source.colorSpace(),settings);
             var input = gpu.upload(source)) {
            double upload = hostMedian(label+" upload", () -> {
                long start=System.nanoTime();
                try (var uploaded = gpu.upload(source)) { return System.nanoTime()-start; }
            });
            double compute = gpuMedian(d,label, e -> gpu.encodeGenerate(e,input));
            try (var e = d.encoder()) {
                e.profile();
                gpu.encodeGenerate(e,input);
                try (var sub = d.queue().submit(e)) {
                    assertTrue(sub.await(Duration.ofMinutes(3)));
                    System.out.println("GT10 first three profiled dispatches " + label + " " +
                            sub.dispatchTimings().stream().limit(3).toList());
                }
            }
            if (size == 4096 && filter == MipSettings.Filter.BOX) baseComparison(d,gpu,input,size);
            double read = hostMedian(label+" read", () -> {
                try (var arena = Arena.ofConfined()) {
                    long start=System.nanoTime();
                    gpu.readback(arena);
                    return System.nanoTime()-start;
                }
            });
            double cpu = hostMedian(label+" CPU", () -> {
                try (var arena = Arena.ofConfined()) {
                    long start=System.nanoTime();
                    MipGenerator.generate(source,settings,arena);
                    return System.nanoTime()-start;
                }
            });
            try (var arena = Arena.ofConfined()) {
                var expected = MipGenerator.generate(source,settings,arena);
                var actual = gpu.readback(arena);
                for (int i=0; i<expected.levels().size(); i++)
                    MipConformance.compare(label, i, expected.levels().get(i), actual.levels().get(i));
            }
            long n=(long)size*size, passBytes=n*20, payload=n*20;
            for (int prev=size; prev>1; prev/=2) {
                int next=prev/2;
                long mid=(long)prev*next;
                long out=(long)next*next*16;
                passBytes += (long)prev*prev*16 + 2*mid*32 + out;
                payload += out;
            }
            System.out.printf(Locale.ROOT,"GT10 size=%d filter=%s upload_ms=%.4f compute_ms=%.4f read_ms=%.4f "+
                    "cpu_ms=%.4f pass_bytes=%d payload_bytes=%d pass_GBs=%.3f stream_GBs=%.3f fraction=%.4f%n",
                    size,filter,upload,compute,read,cpu,passBytes,payload,passBytes/(1e6*compute),bandwidth,
                    passBytes/(1e6*compute*bandwidth));
        }
    }

    @Test void fullChainsAndStreamingRead() {
        assertNotNull(System.getenv("DYNAMISGPU_BENCHMARK_LOCK_FD"), "run Maven under with-benchmark-lock.py");
        try (var device = new MetalProvider().adapters().getFirst().open()) {
            double bandwidth=streaming(device);
            System.out.printf(Locale.ROOT,"GT10 adapter=%s workers=%d stream_bytes=%d stream_GBs=%.3f%n",
                    device.adapter().name(),Runtime.getRuntime().availableProcessors(),STREAM_BYTES,bandwidth);
            for (int size : new int[]{4096,8192}) {
                try (var arena = Arena.ofShared()) {
                    var pixels=arena.allocate(4L*size*size,4);
                    var random=new SplittableRandom(42);
                    for (long i=0; i<pixels.byteSize(); i+=4)
                        pixels.set(ValueLayout.JAVA_INT.withOrder(ByteOrder.LITTLE_ENDIAN),i,random.nextInt());
                    var image=new Image(size,size,PixelFormat.RGBA8_UNORM,ColorSpace.SRGB,4L*size,pixels);
                    for (var filter : MipSettings.Filter.values()) measure(device,image,filter,bandwidth);
                }
            }
        }
    }
}
