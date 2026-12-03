import java.io.*;
import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.*;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import static java.lang.foreign.ValueLayout.*;

public class Timeline {
    static int DEPTH;
    static final int N=128, VOCAB=128256, WORDS=12+418*3;
    static final Set<Integer> FULL=Set.of(0,15,31,62,63,64,95,127);
    static final HexFormat HEX=HexFormat.of();
    static float[][] expected(Path fixture) throws Exception {
        
        float[][] vectors=new float[129][VOCAB];
        var hash=MessageDigest.getInstance("SHA-256");
        for(int j=0;j<=N;j++){
            int pos=DEPTH-1+j;
            byte[] bytes=Files.readAllBytes(fixture.resolve("logits-"+pos+".f32"));
            if(bytes.length!=4*VOCAB)throw new IllegalStateException("frozen digest "+pos);
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(vectors[j]);
            for(float x:vectors[j])if(!Float.isFinite(x))throw new IllegalStateException("nonfinite control "+pos);
        }
        return vectors;
    }
    record Probe(MethodHandle arm,MethodHandle take,MemorySegment buffer) {
        Probe(Path lib,Arena arena) {
            this(symbol(lib,arena,"s15_arm",FunctionDescriptor.of(JAVA_INT,JAVA_INT,JAVA_INT)),
                 symbol(lib,arena,"s15_take",FunctionDescriptor.of(JAVA_INT,ADDRESS,JAVA_INT)),arena.allocate(JAVA_LONG,WORDS));
        }
        static MethodHandle symbol(Path lib,Arena a,String name,FunctionDescriptor desc) {
            return Linker.nativeLinker().downcallHandle(SymbolLookup.libraryLookup(lib,a).find(name).orElseThrow(),desc);
        }
        void arm(int mode,int stratum)throws Throwable { int rc=(int)arm.invokeExact(mode,stratum);if(rc!=0)throw new IllegalStateException("arm "+rc); }
        long[] collect()throws Throwable {
            int rc=(int)take.invokeExact(buffer,WORDS);
            var h=buffer.asSlice(0,12*8).toArray(JAVA_LONG);
            if(rc!=0)throw new IllegalStateException("native audit "+rc+" "+Arrays.toString(h));
            return buffer.asSlice(0,8*(12+h[7]*3)).toArray(JAVA_LONG);
        }
    }
    public static void main(String[] args)throws Throwable {
        if(args[0].equals("vectors")){expected(Path.of(args[1]));System.out.println("129 full-vocabulary reference hashes verified");return;}
        if(args[0].equals("abi")){
            try(var a=Arena.ofConfined()){
                Probe p=new Probe(Path.of(args[1]),a);p.arm(1,0);
                int rc=(int)p.take.invokeExact(p.buffer,WORDS);if(rc!=10)throw new AssertionError(rc);
                System.out.println("Native receipt rejects an empty capture, as required");
            }return;
        }
        DEPTH=Integer.parseInt(args[4]); Path out=Path.of(args[2]);var tokens=Files.readAllLines(Path.of(args[1]));
        if(tokens.size()!=DEPTH+N+1)throw new IllegalArgumentException("token count");
        int[] ids=new int[DEPTH+N];
        for(int j=0;j<ids.length;j++){var t=tokens.get(j+1).split(",");if(Integer.parseInt(t[0])!=j)throw new IllegalArgumentException("position");ids[j]=Integer.parseInt(t[1]);}
        float[][] ref=expected(Path.of(args[3]));
        try(var arena=Arena.ofConfined();var model=LlamaModel.open(Path.of(args[0]),ids.length,LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512);
            var session=model.session();var input=new BufferedReader(new InputStreamReader(System.in));
            var calls=Files.newBufferedWriter(out.resolve("calls.csv"));var intervals=Files.newBufferedWriter(out.resolve("intervals.csv"));var trials=Files.newBufferedWriter(out.resolve("trials.csv"))){
            String lib=System.getProperty("dynamisgpu.metal.library");Probe probe=lib==null?null:new Probe(Path.of(lib),arena);
            if(model.reconstructionWeightCount()!=224 || !Arrays.equals(ref[0],session.prefill(Arrays.copyOf(ids,DEPTH))))throw new IllegalStateException("prefix");
            calls.write("trial,request,offset,position,id,wall_ns,mode,stratum,batches,dispatches,labels,shapes,weights,sampled,gpu_ns,anchor_cpu,anchor_gpu,checked\n");
            intervals.write("trial,offset,ordinal,start_ns,end_ns\n");trials.write("trial,request,start_ns,end_ns,outer_ns\n");
            System.out.println("ready");int tr=0;
            for(String req;(req=input.readLine())!=null&&!req.equals("quit");){
                String[] fields=req.split(":");int phase=fields.length==2?Integer.parseInt(fields[1]):0;
                String mode=fields[0];boolean plain=Set.of("bench","warm","capture").contains(mode);
                if(!plain&&(!Set.of("control","sparse","full","light").contains(mode)||probe==null))throw new IllegalArgumentException(req);
                session.truncate(DEPTH);if(session.position()!=DEPTH)throw new IllegalStateException("truncate");
                long[][] data=new long[N][];long[] wall=new long[N];boolean check=!plain||mode.equals("capture");tr++;
                long start=System.nanoTime();
                for(int i=0;i<N;i++){
                    int m=switch(mode){case "control" -> 1;case "sparse" -> 2;case "full" -> FULL.contains(i)?3:1;case "light" -> 4;default -> 0;};
                    int stratum=m==2?(i+phase)%8:m==4?(i+phase)%32:0;
                    if(m!=0)probe.arm(m,stratum);
                    long tick=System.nanoTime();
                    float[] y=session.decode(ids[DEPTH+i]);if(y.length!=VOCAB||!Float.isFinite(y[0]))throw new IllegalStateException("vocabulary width");
                    wall[i]=System.nanoTime()-tick;
                    if(m!=0)data[i]=probe.collect();
                    if(check&&!Arrays.equals(ref[i+1],y))throw new IllegalStateException("frozen output "+(DEPTH+i)+" "+req);
                }
                long end=System.nanoTime();
                if(session.position()!=DEPTH+N)throw new IllegalStateException("suffix");
                for(int i=0;i<N;i++){
                    StringBuilder row=new StringBuilder().append(tr).append(',').append(req).append(',').append(i).append(',').append(DEPTH+i).append(',').append(ids[DEPTH+i]).append(',').append(wall[i]);
                    long[] obs=data[i];for(int h=0;h<11;h++)row.append(',').append(obs==null?0:obs[h]);
                    calls.write(row.append(',').append(check?1:0).append('\n').toString());
                    if(obs!=null)for(int s=0;s<obs[7];s++){
                        int a=12+3*s;intervals.write(tr+","+i+","+obs[a]+","+obs[a+1]+","+obs[a+2]+"\n");}
                }
                trials.write(tr+","+req+","+start+","+end+","+(end-start)+"\n");calls.flush();intervals.flush();trials.flush();
                System.out.println("result "+req+" "+(end-start));
            }
        }
    }
}
