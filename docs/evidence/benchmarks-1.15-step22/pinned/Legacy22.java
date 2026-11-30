package org.dynamisengine.nn.step10;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Set;
import org.dynamisengine.gpu.metal.MetalProvider;
import org.dynamisengine.gpu.primitives.PagedKvCache;

/** The original Step 10 model and backend binaries with a resident prefix and a variable-length test driver. */
public final class Legacy22 {
    public static void main(String[] args) throws Exception {
        Path checkpoint = Path.of(args[0]), tokens = Path.of(args[1]), out = Path.of(args[2]);
        int depth = Integer.parseInt(args[3]), steps = Integer.parseInt(args[4]);
        var lines = Files.readAllLines(tokens);
        if (!lines.getFirst().equals("position,input_token") || lines.size() != 1+depth+steps) throw new IllegalStateException("Ledger length");
        int[] ids = new int[depth+steps];
        for (int p = 0; p < ids.length; p++) {
            String[] cells = lines.get(p+1).split(",");
            ids[p] = Integer.parseInt(cells[1]);
            if (cells.length != 2 || Integer.parseInt(cells[0]) != p || ids[p] < 0 || ids[p] >= LlamaMetal.VOCAB) throw new IllegalStateException("Token "+p);
        }
        if (ids[0] != 128000 || depth % 512 != 0) throw new IllegalStateException("Prefix");
        var origins = new StringBuilder("class,location\n");
        for (var cls : new Class<?>[]{Legacy22.class, LlamaMetal.class, Gguf.class, MetalProvider.class,
                PagedKvCache.class, org.dynamisengine.gpu.api.compute.GpuCommandEncoder.class,
                org.dynamisengine.gpu.primitives.QuantizedGemm.class, org.dynamisengine.vectrix.nn.BlockQuant.class,
                org.dynamisengine.vectrix.core.Vector3f.class}) {
            origins.append(cls.getName()).append(',').append(Path.of(cls.getProtectionDomain().getCodeSource().getLocation().toURI()).toRealPath()).append('\n');
        }
        Files.writeString(out.resolve("origins.csv"), origins);
        var adapter = new MetalProvider().adapters().stream().filter(a -> a.name().contains("M4 Max")).findFirst().orElseThrow();
        try (var file = Gguf.open(checkpoint); var device = adapter.open(); var model = new LlamaMetal(device,file,ids.length);
             var sequence = model.sequence(); var stdin = new BufferedReader(new InputStreamReader(System.in))) {
            if (model.prefillReconstruction(true) != 224) throw new IllegalStateException("Reconstruction fallback");
            var cacheField = LlamaMetal.class.getDeclaredField("cache");
            cacheField.setAccessible(true);
            var cache = (PagedKvCache) cacheField.get(model);
            long start = System.nanoTime();
            byte[] last = null;
            for (int p = 0; p < depth; p += 512) {
                last = model.append(sequence, ids, p, 512, new int[]{p+511}, false).logits()[0];
            }
            System.err.println("legacy-prefix-ns "+(System.nanoTime()-start));
            if (last == null || last.length != 4*LlamaMetal.VOCAB || sequence.tokens() != depth) throw new IllegalStateException("Prefix result");
            Files.write(out.resolve("logits-"+(depth-1)+".f32"), last);
            int[] prefixPages = sequence.pages();
            float[] host = new float[LlamaMetal.VOCAB];
            System.out.println("ready");
            for (String cmd; (cmd = stdin.readLine()) != null && !cmd.equals("quit"); ) {
                if (!Set.of("warm","bench","capture").contains(cmd)) throw new IllegalArgumentException(cmd);
                cache.truncate(sequence, depth);
                if (!Arrays.equals(prefixPages, sequence.pages())) throw new IllegalStateException("Prefix pages changed");
                long[] times = new long[steps]; long all = System.nanoTime();
                for (int i = 0; i < steps; i++) {
                    int pos = depth+i;
                    long begin = System.nanoTime();
                    byte[] raw = model.append(sequence, ids, pos, 1, new int[]{pos}, false).logits()[0];
                    if (raw.length != 4*host.length) throw new IllegalStateException("Incomplete logits");
                    ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(host);
                    if (!Float.isFinite(host[0])) throw new IllegalStateException("Nonfinite logit");
                    times[i] = System.nanoTime()-begin;
                    if (cmd.equals("capture")) Files.write(out.resolve("logits-"+pos+".f32"),raw);
                }
                long total = System.nanoTime()-all;
                if (sequence.tokens() != ids.length) throw new IllegalStateException("KV position");
                var record = new StringBuilder("result ").append(cmd).append(' ').append(total);
                for (long t : times) record.append(' ').append(t);
                System.out.println(record);
            }
        }
    }
}
