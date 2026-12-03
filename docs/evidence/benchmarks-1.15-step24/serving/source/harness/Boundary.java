package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.*;
import java.io.PrintWriter;
import java.nio.ByteOrder;
import java.nio.ByteBuffer;
import java.util.*;

public final class Boundary {
    static int[] ids(int count,int seed) {
        var rng=new Random(seed);
        int[] a=new int[count]; for(int i=0;i<a.length;i++) a[i]=10+rng.nextInt(31800);
        return a;
    }
    static byte[] bytes(float[] a) {
        var b=ByteBuffer.allocate(a.length*4).order(ByteOrder.LITTLE_ENDIAN);
        b.asFloatBuffer().put(a);return b.array();
    }
    static final LlamaModel.PrefillPrecision ALLOW=LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512;
    static final LlamaModel.PrefillPrecision PACK=LlamaModel.PrefillPrecision.PACKED;
    static void check(boolean b){if(!b)throw new AssertionError();}
    static void rejects(Class<? extends RuntimeException> c,Runnable r){try{r.run();}catch(RuntimeException x){if(c.isInstance(x))return;throw x;}throw new AssertionError("Accepted "+c);}
    public static void main(String[] args) throws Exception {
        Path out=Path.of(args[1]);try(var m=LlamaModel.open(Path.of(args[0]),4096,ALLOW);var a=m.session();var b=m.openSession(PACK);
                var log=new PrintWriter(Files.newBufferedWriter(out.resolve("boundary.csv")))){
            a.append(ids(63,23));b.append(ids(69,231));check(a.position()==63 && b.position()==69);
            log.println("scenario,user,original_position,private_rows,policy,selected_position");
            int[][] sizes={{0,0},{18,0,32,7},{127,128,128,128},{128,128,128,128},{128,128,128,129},{511,1},{512,0},{513,1},{0,511},{1,512}};
            int idx=0;
            for(int scenario=0;scenario<sizes.length;scenario++){
                var branches=new ArrayList<LlamaModel.Session>();
                var tickets=new ArrayList<LlamaModel.PendingQuestion>();
                float[][] ordinary=new float[sizes[scenario].length][];
                float[][] continuation=new float[sizes[scenario].length][];
                for(int j=0;j<sizes[scenario].length;j++){
                    var src=(j%2==0?a:b);var precision=j%2==0?ALLOW:PACK;
                    int[] question=ids(sizes[scenario][j]+1,31+scenario*10+j);
                    try(var ref=src.fork(precision)){
                        ordinary[j]=ref.prefill(question);continuation[j]=ref.decode(31+j);
                    }
                    var branch=src.fork(precision);branches.add(branch);tickets.add(branch.question(question));
                }
                System.err.println("BOUNDARY_BEGIN "+scenario+" "+Arrays.toString(sizes[scenario]));
                m.ingestQuestions(tickets);m.ingestQuestions(tickets);
                System.err.println("BOUNDARY_INGEST_END "+scenario);
                for(int j=0;j<tickets.size();j++){
                    var branch=branches.get(j);
                    int original=(j%2==0?a:b).position();
                    float[] actual=tickets.get(j).finish();check(branch.position()==original+sizes[scenario][j]+1);
                    log.printf("%d,%d,%d,%d,%s,%d%n",scenario,j,original,sizes[scenario][j],j%2==0?"ALLOW":"PACKED",branch.position());
                    float[] follow=branch.decode(31+j);
                    for(var vs:new float[][][]{{ordinary[j],actual},{continuation[j],follow}}){
                        Files.write(out.resolve("ordinary/logits-"+idx+".f32"),bytes(vs[0]));
                        Files.write(out.resolve("packed/logits-"+idx+".f32"),bytes(vs[1]));idx++;
                    }
                    tickets.get(j).close();branch.close();
                }
                System.err.println("BOUNDARY_END "+scenario);
            }
            try(var first=a.fork(ALLOW);var second=b.fork(PACK);var t1=first.question(ids(16,110));var t2=second.question(ids(16,119))){
                rejects(IllegalArgumentException.class,()->m.ingestQuestions(List.of(t1,t1)));
                t1.close();m.ingestQuestions(List.of(t1,t2));check(second.position()==69);t2.close();
                check(first.position()==63 && second.position()==69);
                try(var ref=b.fork(PACK)){check(Arrays.equals(ref.decode(552),second.decode(552)));}
                try(var ref=a.fork(ALLOW)){check(Arrays.equals(ref.decode(545),first.decode(545)));}
            }
            try(var first=a.fork(PACK);var t=first.question(ids(17,223));var second=b.fork(PACK);var t2=second.question(ids(7,123))){
                second.close();m.ingestQuestions(List.of(t,t2));
                rejects(IllegalStateException.class,t2::finish);
                t.finish();check(first.position()==80);
            }
            try(var f=b.fork(PACK);var t=f.question(ids(1,11))){
                rejects(IllegalStateException.class,()->f.truncate(0));t.close();check(f.position()==69);
                rejects(IllegalArgumentException.class,()->f.question(new int[]{-1}));check(f.position()==69);
            }
            var fillers=new ArrayList<LlamaModel.Session>();
            try(var x=b.fork(PACK);var y=a.fork(PACK);var one=x.question(new int[]{7,8});var two=y.question(new int[]{31,45,99})){
                try {
                    for(int i=0;i<60;i++){var f=a.fork(PACK);fillers.add(f);f.decode(75);}
                    try {
                        m.ingestQuestions(List.of(one,two));throw new AssertionError("Expected pool exhaustion");
                    } catch(org.dynamisengine.gpu.api.compute.ComputeException ex) {
                        check(ex.code()==org.dynamisengine.gpu.api.compute.ComputeException.Code.RESOURCE_EXHAUSTED);
                    }
                    check(x.position()==69 && y.position()==63);
                } finally {fillers.forEach(LlamaModel.Session::close);}
                try(var ref=b.fork(PACK)){check(Arrays.equals(x.decode(90),ref.decode(90)));}
                try(var ref=a.fork(PACK)){check(Arrays.equals(y.decode(45),ref.decode(45)));}
            }
            check(a.position()==63 && b.position()==69);
            Files.writeString(out.resolve("quality-rows.txt"),Integer.toString(idx));
            Files.writeString(out.resolve("lifecycle.txt"),"partial-page and unrelated prefixes; pending close before and after ingestion; unchanged reference logits on retry; close one branch before batch; stale and duplicate requests; partial batch KV exhaustion, both committed branches bit-identical on retry; one-token; mixed policies\n");
        }
    }
}
