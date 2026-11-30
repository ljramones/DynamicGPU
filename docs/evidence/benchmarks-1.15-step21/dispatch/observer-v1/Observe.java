import java.io.*;
import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HexFormat;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

public final class Observe {
    static final ValueLayout.OfInt INT = ValueLayout.JAVA_INT;
    static String digest(float[] values, ByteBuffer bytes, MessageDigest sha) {
        if (values.length != 128256) throw new AssertionError("incomplete vocabulary");
        bytes.asFloatBuffer().put(values);
        return HexFormat.of().formatHex(sha.digest(bytes.array()));
    }
    public static void main(String[] args) throws Throwable {
        int depth = Integer.parseInt(args[2]);
        var modes = Arrays.stream(args[4].split(",")).mapToInt(Integer::parseInt).toArray();
        var file = Files.readAllLines(Path.of(args[1]));
        int[] ids = new int[file.size()-1];
        for (int i=0;i<ids.length;i++) {
            var row = file.get(i+1).split(",");
            if (Integer.parseInt(row[0]) != i) throw new AssertionError("fixture position");
            ids[i] = Integer.parseInt(row[1]);
        }
        var sha = MessageDigest.getInstance("SHA-256");
        var bytes = ByteBuffer.allocate(128256*4).order(ByteOrder.LITTLE_ENDIAN);
        try (var arena = Arena.ofConfined();
             var model = LlamaModel.open(Path.of(args[0]), ids.length, LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512);
             var session = model.session();
             var writer = Files.newBufferedWriter(Path.of(args[3]))) {
            var lib = SymbolLookup.libraryLookup(Path.of(System.getProperty("dynamisgpu.metal.library")),arena);
            var link = Linker.nativeLinker();
            MethodHandle arm = link.downcallHandle(lib.find("s20_arm").orElseThrow(),FunctionDescriptor.of(INT));
            MethodHandle take = link.downcallHandle(lib.find("s20_receipt").orElseThrow(),FunctionDescriptor.of(INT,ValueLayout.ADDRESS));
            var out = arena.allocate(INT,10);
            if (model.reconstructionWeightCount()!=224) throw new AssertionError("expected prefill weight route");
            writer.write("pass,mode,input_position,ordinary,exact,head2,combine,visible_keys,split_keys,partitions,workgroups_per_layer,threads_per_group,all_dispatches,sha256\n");
            var prefix = session.prefill(Arrays.copyOf(ids,depth));
            for(int pass=0;pass<modes.length;pass++) {
                int mode=modes[pass];
                if(mode>=0) Class.forName("org.dynamisengine.gpu.primitives.AttentionF16").getMethod("step21Route", int.class).invoke(null,mode);
                session.truncate(depth);
                writer.write(pass+","+mode+","+(depth-1)+",0,0,0,0,0,0,0,0,0,0,"+digest(prefix,bytes,sha)+"\n");
            for (int i=depth;i<ids.length;i++) {
                if ((int)arm.invokeExact()!=0) throw new AssertionError("observer arm at "+i);
                var logits=session.decode(ids[i]);
                int rc=(int)take.invokeExact(out);
                int[] r=out.toArray(INT);
                if (rc!=0 || r[3]!=i+1) throw new AssertionError("native dispatch receipt at "+i+" rc="+rc+" "+Arrays.toString(r));
                writer.write(pass+","+mode+","+i);
                for (int value:r) writer.write(","+value);
                writer.write(","+digest(logits,bytes,sha)+"\n");
            }
            if (session.position()!=ids.length) throw new AssertionError("final cache position");
            }
        }
    }
}
