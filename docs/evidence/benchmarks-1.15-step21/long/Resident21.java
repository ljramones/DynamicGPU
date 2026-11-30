import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.Map;
import org.dynamisengine.gpu.primitives.PagedKvCache;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/** The route is selected on the model's own encoding thread, before clocking a complete response. */
public final class Resident21 {
    static final int VOCAB = 128256;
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
    static byte[] words(float[] v) {
        if (v.length != VOCAB) throw new IllegalStateException("Incomplete vocabulary");
        ByteBuffer b = ByteBuffer.allocate(v.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        b.asFloatBuffer().put(v);
        return b.array();
    }
    static String digest(int[] v) throws Exception {
        ByteBuffer b = ByteBuffer.allocate(v.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        b.asIntBuffer().put(v);
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b.array()));
    }
    static String suffix(int[] v, int start) {
        StringBuilder s = new StringBuilder();
        for (int i = start; i < v.length; ++i) { if (s.length() > 0) s.append(':'); s.append(v[i]); }
        return s.toString();
    }
    public static void main(String[] args) throws Exception {
        final Path modelPath = Path.of(args[0]);
        final Path tokenFile = Path.of(args[1]);
        final Path out = Path.of(args[2]);
        final int depth = Integer.parseInt(args[3]);
        final int steps = Integer.parseInt(args[4]);
        final Map<String,Integer> routes = new HashMap<>();
        for (String line : Files.readAllLines(Path.of(args[5])).subList(1, Files.readAllLines(Path.of(args[5])).size())) {
            String[] cols = line.split(",");
            if (routes.put(cols[0], Integer.parseInt(cols[1])) != null) throw new IllegalArgumentException(line);
        }
        Method setRoute = routes.containsValue(-1) ? null : Class.forName(ORIGINS[6]).getMethod("step21Route", int.class);
        if (setRoute == null && !routes.values().stream().allMatch(v -> v == -1)) throw new IllegalArgumentException("Mixed clean and toggle routes");
        StringBuilder origins = new StringBuilder("class,jar\n");
        for (String name : ORIGINS) {
            Class<?> c = Class.forName(name,false,Resident21.class.getClassLoader());
            Path jar = Path.of(c.getProtectionDomain().getCodeSource().getLocation().toURI()).toRealPath();
            origins.append(name).append(',').append(jar).append('\n');
        }
        Files.writeString(out.resolve("origins.csv"),origins);
        var lines = Files.readAllLines(tokenFile);
        int[] ids = new int[depth+steps];
        if (lines.size()!=ids.length+1 || !lines.getFirst().equals("position,input_token")) throw new IllegalArgumentException("Token ledger");
        for (int i=0; i<ids.length; i++) {
            var cols=lines.get(i+1).split(",");
            if (Integer.parseInt(cols[0])!=i) throw new IllegalArgumentException("Token order");
            ids[i]=Integer.parseInt(cols[1]);
        }
        Path mapLog = out.resolve("maps.csv");
        Files.writeString(mapLog,"command,prefix_hash,end_hash,prefix_pages,end_pages,suffix_pages\n");
        Path pageLog = out.resolve("capture-append.csv");
        Files.writeString(pageLog,"command,call,visible_keys,pages,map_hash,suffix_pages\n");
        try (var model = LlamaModel.open(modelPath, ids.length, LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512);
             var session = model.session();
             var stdin = new BufferedReader(new InputStreamReader(System.in))) {
            if (model.reconstructionWeightCount()!=224 || model.capacity()!=ids.length || model.vocabularySize()!=VOCAB)
                throw new IllegalStateException("Model capacity/precision/vocabulary");
            Field field = session.getClass().getDeclaredField("sequence");
            field.setAccessible(true);
            var sequence = (PagedKvCache.Sequence)field.get(session);
            long startPrefix=System.nanoTime();
            float[] prefixLogits=session.prefill(Arrays.copyOf(ids,depth));
            System.err.println("public-prefix-ns "+(System.nanoTime()-startPrefix));
            Files.write(out.resolve("prefix.f32"),words(prefixLogits));
            int[] originalPrefix=sequence.pages();
            Files.writeString(out.resolve("prefix-pages.txt"), Arrays.toString(originalPrefix));
            if (session.position()!=depth || originalPrefix.length!=depth/64) throw new IllegalStateException("Prefix depth");
            System.out.println("ready");
            for (String cmd; (cmd=stdin.readLine())!=null && !cmd.equals("quit");) {
                String[] command=cmd.split("[.]",-1);
                if (command.length!=2 || !routes.containsKey(command[1])) throw new IllegalArgumentException(cmd);
                String op=command[0],ticket=command[1];
                boolean capture=op.equals("capture");
                if (!capture && !op.equals("warm") && !op.equals("bench")) throw new IllegalArgumentException(cmd);
                int policy=routes.get(ticket);
                if (setRoute!=null) setRoute.invoke(null,policy);
                session.truncate(depth);
                int[] startPages=sequence.pages();
                if (!Arrays.equals(originalPrefix,startPages) || session.position()!=depth) throw new IllegalStateException("Prefix pages changed");
                Path captureDir=out.resolve(ticket);
                if (capture) Files.createDirectory(captureDir);
                StringBuilder appendAudit = new StringBuilder();
                long[] ns=new long[steps];
                long start=System.nanoTime();
                for (int i=0; i<steps; i++) {
                    long t=System.nanoTime();
                    float[] logits=session.decode(ids[depth+i]);
                    ns[i]=System.nanoTime()-t;
                    if (logits.length!=VOCAB || !Float.isFinite(logits[0])) throw new IllegalStateException("Full logits");
                    if (capture) {
                        Files.write(captureDir.resolve("logits-"+(depth+i)+".f32"),words(logits));
                        if (i%64==0) {
                            int[] map=sequence.pages();
                            appendAudit.append(cmd).append(',').append(i+1).append(',').append(depth+i+1)
                                .append(',').append(map.length).append(',').append(digest(map)).append(',')
                                .append(suffix(map,originalPrefix.length)).append('\n');
                        }
                    }
                }
                long total=System.nanoTime()-start;
                int[] endPages=sequence.pages();
                if (endPages.length!=(depth+steps)/64 || session.position()!=depth+steps
                    || !Arrays.equals(originalPrefix,Arrays.copyOf(endPages,originalPrefix.length))) throw new IllegalStateException("End pages");
                Files.writeString(mapLog,cmd+","+digest(startPages)+","+digest(endPages)+","+startPages.length+","+endPages.length+","
                    +suffix(endPages,startPages.length)+"\n",StandardOpenOption.APPEND);
                if (capture) Files.writeString(pageLog,appendAudit,StandardOpenOption.APPEND);
                var result=new StringBuilder("result ").append(cmd).append(' ').append(total);
                for (long v:ns) result.append(' ').append(v);
                System.out.println(result);
            }
        }
    }
}
