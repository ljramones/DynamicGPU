package org.dynamisengine.nn.inference.llama31metal;

import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.*;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.primitives.*;

/** Test-only measurement after a real packed prefill; read only valid private cache words. */
final class Isolate23 {
    private static final int PAGE = 64, KV = 8, HD = 128, PREFIX = 32768;
    private static final int PAGE_BYTES = PAGE * KV * HD * 2;

    static String hash(byte[] bytes) throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
    }
    static void run(Path out, MetalGraph graph, GpuDevice device, PagedKvCache.Sequence root,
                    int[][] inputs, int[] next, int replacement, SharedModelAttention helper) throws Exception {
        var cache = (PagedKvCache)BatchQuestions.field(graph, "cache");
        var prior = new LinkedHashMap<String,String>();
        try (var log = new PrintWriter(Files.newBufferedWriter(out.resolve("isolation.csv")))) {
            log.println("case,user,row,kind,sha256,comparison,pass");
            for (int variant=0;variant<2;variant++) {
                int[][] tokens=Arrays.stream(inputs).map(int[]::clone).toArray(int[][]::new);
                int changed=tokens[1].length-2;
                if (tokens[1][changed]==replacement) throw new IllegalStateException("Missing perturbation");
                if (variant==1) tokens[1][changed]=replacement;
                var requests = new ArrayList<PagedKvCache.Sequence>();
                try {
                    for(int u=0;u<4;u++) requests.add(graph.forkForTest(root));
                    graph.ingestPacked(requests,tokens);
                    var keys=cache.keys(31);var values=cache.values(31);
                    try (var e=device.encoder()) {
                        var reads=new LinkedHashMap<String,GpuReadback>();
                        for(int u=0;u<4;u++) {
                            int[] pages=requests.get(u).pages();
                            for(int j=PREFIX/PAGE;j<pages.length;j++) {
                                for(int v=0;v<2;v++) {
                                    var buf=v==0?keys:values;
                                    try(var region=buf.slice((long)pages[j]*PAGE_BYTES,PAGE_BYTES)) {
                                        reads.put(u+"-"+(j-PREFIX/PAGE)+"-"+v,e.download(region));
                                    }
                                }
                            }
                        }
                        try (var s=device.queue().submit(e)) {
                            if(!s.await(Duration.ofMinutes(2))) throw new IllegalStateException("Isolation readback timed out");
                            for(int u=0;u<4;u++) for(int v=0;v<2;v++) {
                                byte[] page=null;
                                for(int pos=0;pos<tokens[u].length-1;pos++) {
                                    if(pos%PAGE==0) page=reads.get(u+"-"+(pos/PAGE)+"-"+v).bytes();
                                    byte[] row=new byte[KV*HD*2];
                                    for(int head=0;head<KV;head++)
                                        System.arraycopy(page,((head*PAGE+pos%PAGE)*HD)*2,row,head*HD*2,HD*2);
                                    check(log,prior,variant,u,pos,v==0?"last_layer_k":"last_layer_v",hash(row),u==1&&pos==changed);
                                }
                            }
                        }
                    }
                    var answers=graph.decodeFour(root,requests,next,helper,true);
                    for(int u=0;u<4;u++) check(log,prior,variant,u,-1,"logits",hash(BatchQuestions.bytes(answers[u])),u==1);
                } finally {for(var sequence:requests) sequence.close();}
            }
        }
    }
    private static void check(PrintWriter writer,Map<String,String> prior,int variant,int u,int pos,String kind,
                              String h,boolean shouldChange) {
        String key=u+"-"+pos+"-"+kind;
        String want=variant==0?"original":shouldChange?"different":"identical";
        boolean passed=variant==0 || (h.equals(prior.get(key))!=shouldChange);
        writer.println(variant+","+u+","+pos+","+kind+","+h+","+want+","+passed);writer.flush();
        if(!passed) throw new IllegalStateException("Isolation check failed at "+key+": "+want);
        if(variant==0) prior.put(key,h);
    }
}
