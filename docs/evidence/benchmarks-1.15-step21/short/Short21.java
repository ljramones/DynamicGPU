import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Set;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

public final class Short21 {
    static final int STEPS = 128, VOCAB = 128256;
    static byte[] pageBytes(int[] pages) {
        var bytes = ByteBuffer.allocate(pages.length * Integer.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asIntBuffer().put(pages);
        return bytes.array();
    }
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
            var cls=Class.forName(name,false,Short21.class.getClassLoader());
            var path=Path.of(cls.getProtectionDomain().getCodeSource().getLocation().toURI()).toRealPath();
            data.append(name).append(',').append(path).append('\n');
        }
        Files.writeString(out.resolve("origins.csv"),data);
    }
    public static void main(String[] args) throws Exception {
        if (args.length == 2 && args[0].equals("origins")) { origins(Path.of(args[1])); return; }
        int depth = Integer.parseInt(args[3]);
        Path out = Path.of(args[2]);
        origins(out);
        var lines = Files.readAllLines(Path.of(args[1]));
        if (lines.size() != depth + STEPS + 1 || !lines.getFirst().equals("position,input_token")) {
            throw new IllegalArgumentException("Token ledger");
        }
        int[] ids = new int[depth + STEPS];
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
            var sequenceField = session.getClass().getDeclaredField("sequence");
            sequenceField.setAccessible(true);
            var sequence = (org.dynamisengine.gpu.primitives.PagedKvCache.Sequence) sequenceField.get(session);
            var prefixPages = sequence.pages();
            java.lang.reflect.Method selector = null;
            if (args.length == 5 && args[4].equals("bench-route")) {
                selector = Class.forName("org.dynamisengine.gpu.primitives.AttentionF16").getMethod("step21Route", int.class);
            }
            Path captureDirectory = out.resolve("default");
            Files.createDirectories(captureDirectory);
            Files.write(captureDirectory.resolve("logits-"+(depth-1)+".f32"), serialize(logits));
            System.out.println("ready");
            for (String command; (command = stdin.readLine()) != null && !command.equals("quit");) {
                if (command.equals("pages")) {
                    System.out.println("result pages " + java.util.HexFormat.of().formatHex(pageBytes(sequence.pages())));
                    continue;
                }
                if (command.startsWith("route-") && selector != null) {
                    int mode = Integer.parseInt(command.substring(6));
                    if (mode != 0 && mode != 1 && mode != 4) throw new IllegalArgumentException(command);
                    selector.invoke(null, mode);
                    captureDirectory = out.resolve(command);
                    Files.createDirectories(captureDirectory);
                    Path prefixFile = captureDirectory.resolve("logits-"+(depth-1)+".f32");
                    if (Files.notExists(prefixFile)) Files.write(prefixFile, serialize(logits));
                    System.out.println("result " + command);
                    continue;
                }
                if (!Set.of("warm","bench","capture").contains(command)) throw new IllegalArgumentException(command);
                session.truncate(depth);
                if (!Arrays.equals(prefixPages, sequence.pages())) throw new IllegalStateException("Physical prefix pages changed");
                long[] tokenNanos = new long[STEPS];
                long all = System.nanoTime();
                for (int i = 0; i < STEPS; i++) {
                    long t = System.nanoTime();
                    float[] result = session.decode(ids[depth+i]);
                    tokenNanos[i] = System.nanoTime()-t;
                    if (result.length != VOCAB || !Float.isFinite(result[0])) throw new IllegalStateException("Full logits");
                    if (command.equals("capture")) Files.write(captureDirectory.resolve("logits-"+(depth+i)+".f32"),serialize(result));
                }
                long total = System.nanoTime()-all;
                if (session.position() != depth+STEPS) throw new IllegalStateException("Suffix depth");
                var line = new StringBuilder("result ").append(command).append(' ').append(total);
                for (long nanos:tokenNanos) line.append(' ').append(nanos);
                System.out.println(line);
            }
        }
    }
}
