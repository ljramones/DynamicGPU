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

public final class StaggerQuestions {
    static final int DEPTH=32768, USERS=4, STEPS=24;

    static void until(long deadline) {
        long remaining;
        while ((remaining = deadline - System.nanoTime()) > 0L) java.util.concurrent.locks.LockSupport.parkNanos(remaining);
    }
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
        Path fixture=Path.of(args[1]);
        int[] ids=ledger(fixture.resolve("prefix.csv"));
        int[][] input=new int[USERS][];
        for(int u=0;u<USERS;u++) input[u]=ledger(fixture.resolve("question-"+u+".csv"));
        var stepLines=Files.readAllLines(fixture.resolve("steps.csv"));
        if(ids.length!=DEPTH || stepLines.size()!=STEPS+1) throw new AssertionError("Bad fixture");
        int[][] inputs=new int[STEPS][USERS];
        for(int r=0;r<STEPS;r++){
            String[] fields=stepLines.get(r+1).split(",");
            if(Integer.parseInt(fields[0])!=r || fields.length!=5) throw new AssertionError("Bad step");
            for(int u=0;u<USERS;u++) inputs[r][u]=Integer.parseInt(fields[u+1]);
        }
        for(int u=0;u<USERS;u++) if(inputs[0][u]!=input[u][input[u].length-1]) throw new AssertionError("Question handoff");
        try (var model=LlamaModel.open(Path.of(args[0]), DEPTH+USERS*256,
                    LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512);
                var sess=model.session();
                var log=new PrintWriter(Files.newBufferedWriter(out.resolve("arrivals.csv")));
                var maps=new PrintWriter(Files.newBufferedWriter(out.resolve("pages.csv")));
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
                Files.writeString(out.resolve("prefix-pages.txt"),Arrays.toString(pages));
                maps.println("pair,slot,route,user,tokens,verified_prefix_pages,private_pages");
                for(int u=0;u<USERS;u++) {
                    try(var branch=graph.forkForTest(root)) {
                        graph.append(branch,input[u],0,input[u].length-1,new int[0]);
                        for(int r=0;r<STEPS;r++){
                            float[] answer=graph.append(branch,inputs[r],u,1,new int[]{0})[0];
                            Files.write(out.resolve("solo-"+u+"-"+r+".f32"),bytes(answer));
                        }
                    }
                }
                Isolate23.run(out,graph,device,root,input,inputs[0],inputs[1][0],helper);
                log.println("pair,slot,route,fork_ns,private_ingest_ns,hot_ttft_ns,batch_total_ns,calls,outputs,ingest_submissions,response_submissions,ingest_gpu_ns");
                times.println("pair,slot,route,call,batch_ns,intercompletion_ns");
                for(int pair=-2;pair<6;pair++) for(int slot=0;slot<2;slot++) {
                    boolean candidate=((pair+slot+(args[4].equals("confirm")?1:0))&1)==0;
                    String route=candidate?"candidate":"stock";
                    long start=System.nanoTime();
                    var requests=new ArrayList<PagedKvCache.Sequence>(USERS);
                    long ingestSubmissions, responseSubmissions, ingestGpu, fork,privateIngest,first=0,end=0,previousDone=0;
                    long[] duration=new long[STEPS],intercompletion=new long[STEPS];
                    float[][][] captured=pair==-2?new float[STEPS][][]:null;
                    try {
                        long before = graph.graphSubmissions(), beforeGpu = graph.graphGpuNs();
                        long privateStart = start;
                        fork = 0L;
                        for (int u = 0; u < USERS; u++) {
                            until(start + 50_000_000L * u);
                            long beforeFork = System.nanoTime();
                            requests.add(graph.forkForTest(root));
                            fork += System.nanoTime() - beforeFork;
                            if (!candidate) graph.append(requests.get(u), input[u], 0, input[u].length-1, new int[0]);
                        }
                        if (candidate) graph.ingestPacked(requests,input);
                        ingestSubmissions=graph.graphSubmissions()-before;
                        ingestGpu=graph.graphGpuNs()-beforeGpu;
                        if(ingestSubmissions!=(candidate?1:4)) throw new IllegalStateException("submission count");
                        privateIngest=System.nanoTime()-privateStart;
                        for(int r=0;r<STEPS;r++){
                            long begin=System.nanoTime();
                            var answers=graph.decodeFour(root,requests,inputs[r],helper,true);
                            long done=System.nanoTime();duration[r]=done-begin;
                            intercompletion[r]=r==0?done-start:done-previousDone;previousDone=done;
                            if(r==0) first=done-start;
                            if(r==STEPS-1) end=done-start;
                            if(captured!=null) captured[r]=answers;
                        }
                        responseSubmissions=graph.graphSubmissions()-before;
                        if(responseSubmissions!=STEPS+ingestSubmissions) throw new IllegalStateException("response submission count");
                        var used=new java.util.HashSet<Integer>();
                        for(int u=0;u<USERS;u++) {
                            var next=requests.get(u);
                            int[] physical=next.pages();
                            if(next.tokens()!=DEPTH+input[u].length-1+STEPS
                                    || !Arrays.equals(Arrays.copyOf(physical,pages.length),pages))
                                throw new IllegalStateException("Forked KV map changed");
                            int[] privateIds=Arrays.copyOfRange(physical,pages.length,physical.length);
                            for(int page:privateIds) if(!used.add(page)) throw new IllegalStateException("Private suffix aliases");
                            maps.printf("%d,%d,%s,%d,%d,%d,%s%n",pair,slot,route,u,next.tokens(),pages.length,
                                    Arrays.stream(privateIds).mapToObj(Integer::toString).collect(java.util.stream.Collectors.joining("|")));
                        }
                        maps.flush();
                    } finally {
                        for(var q:requests) q.close();
                    }
                    log.printf("%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",pair,slot,route,fork,privateIngest,first,end,STEPS,STEPS*USERS,ingestSubmissions,responseSubmissions,ingestGpu);
                    for(int r=0;r<STEPS;r++) times.printf("%d,%d,%s,%d,%d,%d%n",pair,slot,route,r+1,duration[r],intercompletion[r]);
                    log.flush();times.flush();
                    if(captured!=null) for(int r=0;r<STEPS;r++) for(int u=0;u<USERS;u++)
                        Files.write(out.resolve(route+"-"+u+"-"+r+".f32"),bytes(captured[r][u]));
                }
            }
        }
    }
}
