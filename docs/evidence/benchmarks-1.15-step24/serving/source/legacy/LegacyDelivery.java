package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.*;
import java.util.*;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.primitives.*;

public class LegacyDelivery {
    static Object field(Object x,String n)throws Exception{var f=x.getClass().getDeclaredField(n);f.setAccessible(true);return f.get(x);}
    public static void main(String[] args)throws Exception{
        Path out=Path.of(args[1]),dir=Path.of("/private/tmp/step23-fixture/fixture");
        int[] prefix=Serving.ledger(dir.resolve("prefix.csv"));int[][] q=new int[4][];
        for(int u=0;u<4;u++)q[u]=Serving.ledger(dir.resolve("question-"+u+".csv"));
        var stepLines=Files.readAllLines(dir.resolve("steps.csv"));int[][] steps=new int[Serving.STEPS][4];
        for(int i=0;i<Serving.STEPS;i++){String[] r=stepLines.get(i+1).split(",");for(int j=0;j<4;j++)steps[i][j]=Integer.parseInt(r[j+1]);}
        try(var model=LlamaModel.open(Path.of(args[0]),32768+2048,Serving.ALLOW);var root=model.session();var sink=new Serving.Sink(out)){
            var graph=(MetalGraph)field(model,"graph");var device=(GpuDevice)field(model,"device");var sequence=(PagedKvCache.Sequence)field(root,"sequence");
            root.prefill(prefix);
            var reference=out.resolve("old-ordinary");Files.createDirectory(reference);
            for(int u=0;u<4;u++){
                try(var seq=graph.forkForTest(sequence)){
                    var first=graph.append(seq,q[u],0,q[u].length,new int[]{q[u].length-1})[0];
                    Files.write(reference.resolve(u+"-0.f32"),Boundary.bytes(first));
                    for(int step=1;step<Serving.STEPS;step++){
                        float[] next=graph.append(seq,steps[step],u,1,new int[]{0})[0];
                        Files.write(reference.resolve(u+"-"+step+".f32"),Boundary.bytes(next));
                    }
                }
            }
            try(var helper=new SharedModelAttention(device,Path.of("/private/tmp/step22-shared/cascade.metal"))){
                for(int b=-1;b<4;b++){
                    for(int j=0;j<3;j++){
                        var s=Serving.TRACES.get(2+Math.floorMod(b+j,3));var clients=new Serving.Consumer[4];var samplers=new LlamaModel.Sampler[4];
                        var branches=new ArrayList<PagedKvCache.Sequence>();var replies=new ArrayList<Serving.Reply>();var ingestion=new ArrayList<long[]>();
                        for(int u=0;u<4;u++){clients[u]=new Serving.Consumer(u);samplers[u]=new LlamaModel.Sampler(0,u);}
                        long t=System.nanoTime();long[] arrival=new long[4],admission=new long[4];
                        try{
                            for(int u=0;u<4;u++){
                                arrival[u]=t+s.arrivals()[u]*1_000_000L;Serving.sleepUntil(arrival[u]);admission[u]=System.nanoTime();
                                var seq=graph.forkForTest(sequence);branches.add(seq);long begin=System.nanoTime();
                                graph.append(seq,q[u],0,q[u].length-1,new int[0]);ingestion.add(new long[]{1L<<u,begin,System.nanoTime()});
                            }
                            for(int step=0;step<Serving.STEPS;step++){
                                long begin=System.nanoTime();float[][] rows=graph.decodeFour(sequence,branches,steps[step],helper,true);
                                long ready=System.nanoTime();for(int u=0;u<4;u++){
                                    var row=new Serving.Reply(u,step,rows[u],samplers[u].next(rows[u]),begin,ready);replies.add(row);clients[u].send(row);
                                }
                            }
                        }finally{for(var client:clients)client.close();for(var seq:branches)seq.close();}
                        long end=replies.stream().mapToLong(x->x.received).max().orElseThrow();
                        sink.save(s,b,0,"step23serial",new Serving.Run(t,end,arrival,admission,replies,ingestion));
                    }
                }
            }
        }
    }
}
