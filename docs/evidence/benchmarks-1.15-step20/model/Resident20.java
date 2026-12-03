import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Set;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

public final class Resident20 {
    static final int VOCAB = 128256;
    static byte[] serialize(float[] words) {
        if (words.length != VOCAB) throw new IllegalStateException("Incomplete vocabulary");
        var bytes = ByteBuffer.allocate(words.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asFloatBuffer().put(words);
        return bytes.array();
    }
    static final String[] ORIGINS = {
        "org.dynamisengine.nn.inference.llama31metal.LlamaModel",
        "org.dynamisengine.nn.inference.llama31metal.MetalGraph",
        "org.dynamisengine.gpu.api.compute.GpuCommandEncoder",
        "org.dynamisengine.gpu.metal.MetalDriver",
        "org.dynamisengine.gpu.primitives.QuantizedGemm",
        "org.dynamisengine.gpu.primitives.Rope",
        "org.dynamisengine.gpu.primitives.AttentionF16",
        "org.dynamisengine.vectrix.nn.BlockQuant",
        "org.dynamisengine.vectrix.core.Vector3f"
    };
    static void origins(Path out) throws Exception {
        var data=new StringBuilder("class,jar\n");
        for (String name : ORIGINS) {
            var cls=Class.forName(name,false,Resident20.class.getClassLoader());
            var path=Path.of(cls.getProtectionDomain().getCodeSource().getLocation().toURI()).toRealPath();
            data.append(name).append(',').append(path).append('\n');
        }
        Files.writeString(out.resolve("origins.csv"),data);
    }
    public static void main(String[] args) throws Exception {
        if (args.length == 2 && args[0].equals("origins")) { origins(Path.of(args[1])); return; }
        int depth = Integer.parseInt(args[3]);
        int steps = Integer.parseInt(args[4]);
        Path out = Path.of(args[2]);
        origins(out);
        var lines = Files.readAllLines(Path.of(args[1]));
        if (lines.size() != depth + steps + 1 || !lines.getFirst().equals("position,input_token")) {
            throw new IllegalArgumentException("Token ledger");
        }
        int[] ids = new int[depth + steps];
        for (int i = 0; i < ids.length; i++) {
            var pair = lines.get(i+1).split(",");
            if (Integer.parseInt(pair[0]) != i) throw new IllegalArgumentException("Token position");
            ids[i] = Integer.parseInt(pair[1]);
        }
        try (var model = LlamaModel.open(Path.of(args[0]), ids.length, LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512);
             var session = model.session();
             var stdin = new BufferedReader(new InputStreamReader(System.in))) {
            if (model.reconstructionWeightCount() != 224) throw new IllegalStateException("Reconstruction route");
            int[] prefix = Arrays.copyOf(ids,depth);
            long startPrefix = System.nanoTime();
            float[] logits = session.prefill(prefix);
            System.err.println("public-prefix-ns " + (System.nanoTime()-startPrefix));
            Files.write(out.resolve("logits-"+(depth-1)+".f32"),serialize(logits));
            if (session.position() != depth) throw new IllegalStateException("Prefix depth");
            System.out.println("ready");
            for (String command; (command = stdin.readLine()) != null && !command.equals("quit");) {
                if (!Set.of("warm","bench","capture").contains(command)) throw new IllegalArgumentException(command);
                session.truncate(depth);
                long[] tokenNanos = new long[steps];
                long all = System.nanoTime();
                for (int i = 0; i < steps; i++) {
                    long t = System.nanoTime();
                    float[] result = session.decode(ids[depth+i]);
                    tokenNanos[i] = System.nanoTime()-t;
                    if (result.length != VOCAB || !Float.isFinite(result[0])) throw new IllegalStateException("Full logits");
                    if (command.equals("capture")) {
                        Files.write(out.resolve("logits-"+(depth+i)+".f32"),serialize(result));
                    }
                }
                long total = System.nanoTime()-all;
                if (session.position() != depth+steps) throw new IllegalStateException("Suffix depth");
                var line = new StringBuilder("result ").append(command).append(' ').append(total);
                for (long nanos:tokenNanos) line.append(' ').append(nanos);
                System.out.println(line);
            }
        }
    }
}
