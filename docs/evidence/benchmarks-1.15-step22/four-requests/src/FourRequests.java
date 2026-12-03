package org.dynamisengine.nn.inference.llama31metal;

import java.io.PrintWriter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.primitives.PagedKvCache;
import org.dynamisengine.gpu.primitives.SharedModelAttention;

public final class FourRequests {
    static final int DEPTH=32768, USERS=4, STEPS=24;

    static Object field(Object value, String name) throws Exception {
        var f=value.getClass().getDeclaredField(name);
        f.setAccessible(true);
        return f.get(value);
    }
    static byte[] bytes(float[] row) {
        if (row.length!=128256) throw new IllegalStateException("Vocabulary width");
        ByteBuffer b=ByteBuffer.allocate(4*row.length).order(ByteOrder.LITTLE_ENDIAN);
        b.asFloatBuffer().put(row);
        return b.array();
    }
    static int[] ledger(Path p) throws Exception {
        List<String> lines=Files.readAllLines(p);
        if (!lines.getFirst().equals("position,input_token")) throw new IllegalArgumentException(p.toString());
        int[] result=new int[lines.size()-1];
        for(int i=0;i<result.length;i++) {
            var parts=lines.get(i+1).split(",");
            if(Integer.parseInt(parts[0])!=i) throw new IllegalStateException("Ledger gap");
            result[i]=Integer.parseInt(parts[1]);
        }
        return result;
    }
    public static void main(String[] args) throws Exception {
        Path out=Path.of(args[3]);
        int[] ids=ledger(Path.of(args[1]));
        int[][] inputs=new int[STEPS][USERS];
        for (int r=0;r<STEPS;r++) for (int u=0;u<USERS;u++) inputs[r][u]=ids[DEPTH+96*u+r];
        try (var model=LlamaModel.open(Path.of(args[0]), DEPTH+USERS*64,
                    LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512);
                var sess=model.session();
                var log=new PrintWriter(Files.newBufferedWriter(out.resolve("arrivals.csv")));
                var times=new PrintWriter(Files.newBufferedWriter(out.resolve("calls.csv")))) {
            var graph=(MetalGraph)field(model,"graph");
            var device=(GpuDevice)field(model,"device");
            var root=(PagedKvCache.Sequence)field(sess,"sequence");
            if (model.reconstructionWeightCount()!=224) throw new IllegalStateException("Direct prefill control");
            long pc=System.nanoTime();
            float[] prefix=sess.prefill(Arrays.copyOf(ids,DEPTH));
            long fill=System.nanoTime()-pc;
            Files.write(out.resolve("prefix.f32"),bytes(prefix));
            Files.writeString(out.resolve("cold-prefix-ns.txt"),Long.toString(fill));
            int[] pages=root.pages();
            if(pages.length!=DEPTH/64 || root.tokens()!=DEPTH) throw new IllegalStateException("Prefix pages");
            try(var helper=new SharedModelAttention(device,Path.of(args[2]))) {
                for(int u=0;u<USERS;u++) {
                    try(var branch=graph.forkForTest(root)) {
                        for(int r=0;r<STEPS;r++){
                            float[] answer=graph.append(branch,inputs[r],u,1,new int[]{0})[0];
                            Files.write(out.resolve("solo-"+u+"-"+r+".f32"),bytes(answer));
                        }
                    }
                }
                log.println("pair,slot,route,fork_ns,hot_ttft_ns,batch_total_ns,calls,outputs");
                times.println("pair,slot,route,call,batch_ns");
                for(int pair=-2;pair<6;pair++) for(int slot=0;slot<2;slot++) {
                    boolean candidate=((pair+slot)&1)==1;
                    String route=candidate?"candidate":"stock";
                    long start=System.nanoTime();
                    var requests=new ArrayList<PagedKvCache.Sequence>(USERS);
                    long fork,first=0,end=0;
                    long[] duration=new long[STEPS];
                    float[][][] captured=pair==-2?new float[STEPS][][]:null;
                    try {
                        for(int u=0;u<USERS;u++) requests.add(graph.forkForTest(root));
                        fork=System.nanoTime()-start;
                        for(int r=0;r<STEPS;r++){
                            long begin=System.nanoTime();
                            var answers=graph.decodeFour(root,requests,inputs[r],helper,candidate);
                            long done=System.nanoTime();duration[r]=done-begin;
                            if(r==0) first=done-start;
                            if(r==STEPS-1) end=done-start;
                            if(captured!=null) captured[r]=answers;
                        }
                        for(var next:requests) {
                            if(next.tokens()!=DEPTH+STEPS || !Arrays.equals(Arrays.copyOf(next.pages(),pages.length), pages))
                                throw new IllegalStateException("Forked KV map changed");
                        }
                        long distinct=requests.stream().map(q->q.pages()[pages.length]).distinct().count();
                        if(distinct!=USERS) throw new IllegalStateException("Private suffix aliases");
                    } finally {
                        for(var q:requests) q.close();
                    }
                    log.printf("%d,%d,%s,%d,%d,%d,%d,%d%n",pair,slot,route,fork,first,end,STEPS,STEPS*USERS);
                    for(int r=0;r<STEPS;r++) times.printf("%d,%d,%s,%d,%d%n",pair,slot,route,r+1,duration[r]);
                    log.flush();times.flush();
                    if(captured!=null) for(int r=0;r<STEPS;r++) for(int u=0;u<USERS;u++)
                        Files.write(out.resolve(route+"-"+u+"-"+r+".f32"),bytes(captured[r][u]));
                }
            }
        }
    }
}
