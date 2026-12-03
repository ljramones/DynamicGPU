package org.dynamisengine.gpu.primitives;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.*;
import java.nio.file.*;
import java.io.*;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.*;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.spi.ComputeDriver;
import org.dynamisengine.gpu.metal.MetalProvider;

public final class SharedPrefixProbe {
    static final int HEADS=32, KV=8, WIDTH=128, PAGE=64, PREFIX=32768, LAYERS=2;
    static final int[] TAIL={1,29,64,97};
    static final float SCALE=(float)(1.0/Math.sqrt(WIDTH));
    static final AttentionF16.DecodeBatch SHAPE=AttentionF16.DecodeBatch.of(HEADS,KV,WIDTH);
    static final Duration WAIT=Duration.ofSeconds(120);
    static final MethodHandle SHARED_FLASH;
    static {
        try {
            Method fused=Arrays.stream(AttentionF16.class.getDeclaredMethods())
                    .filter(m->m.getName().equals("fused") && m.getParameterCount()==11).findFirst().orElseThrow();
            SHARED_FLASH=MethodHandles.privateLookupIn(AttentionF16.class,MethodHandles.lookup()).unreflect(fused);
        } catch (IllegalAccessException e) { throw new ExceptionInInitializerError(e); }
    }
    static GpuBuffer alloc(GpuDevice d,long bytes) {
        return d.allocate(new BufferDescriptor(bytes,EnumSet.of(BufferUsage.STORAGE,BufferUsage.TRANSFER_SOURCE,BufferUsage.TRANSFER_DESTINATION),Placement.PRIVATE));
    }
    static void check(boolean ok,String msg) { if(!ok) throw new AssertionError(msg); }
    static long finish(GpuDevice d,GpuCommandEncoder e) {
        try(var sub=d.queue().submit(e)) {
            check(sub.await(WAIT),"GPU timeout");
            check(sub.dispatchTimings().isEmpty(),"profiling active");
            return sub.gpuTime().orElseThrow().toNanos();
        }
    }
    static final short[] EXPAND=new short[256];
    static { for(int i=0;i<256;i++) EXPAND[i]=Float.floatToFloat16((byte)i/128f); }
    static void uploadBytes(GpuDevice d,GpuBuffer target,byte[] data,boolean query) {
        int chunk=1<<20;
        for(int from=0;from<data.length;from+=chunk) {
            int n=Math.min(chunk,data.length-from);
            byte[] encoded=new byte[2*n];
            for(int i=0;i<n;i++) {
                short half=query?Float.floatToFloat16(data[from+i]/32f):EXPAND[data[from+i]&255];
                encoded[2*i]=(byte)half;
                encoded[2*i+1]=(byte)(half>>>8);
            }
            try(var e=d.encoder();var slice=target.slice(2L*from,encoded.length)) {e.upload(slice,encoded);finish(d,e);}
        }
    }
    static byte[] read(GpuDevice d,GpuBuffer b) {
        try(var e=d.encoder()) {var a=e.download(b);finish(d,e);return a.bytes();}
    }
    static String hash(byte[] x)throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(x));
    }
    static GpuComputePipeline pipe(GpuDevice d,KernelBundle shaders,String name,int threads,Access... access) {
        var bindings=new ArrayList<BindingLayout.BufferBinding>();
        for(int i=0;i<access.length;i++) bindings.add(new BindingLayout.BufferBinding(i,access[i],4));
        return d.pipeline(new PipelineDescriptor(shaders,name,new BindingLayout(bindings,8),
                new Dimensions(threads,1,1),Map.of(),Set.of(GpuCapabilities.FP32,GpuCapabilities.FP16),Set.of()));
    }
    static void arrange(GpuDevice d,PagedKvCache cache,int pages,boolean shuffle,int seed,boolean shared,
                        List<PagedKvCache.Sequence> requests,PagedKvCache.Sequence root,int batch) {
        try(var e=d.encoder()) {
            if(shuffle) {
                var placeholders=new ArrayList<PagedKvCache.Sequence>();
                for(int i=0;i<pages;i++) {var s=cache.newSequence();cache.reserve(e,s,PAGE);placeholders.add(s);}
                Collections.shuffle(placeholders,new Random(seed*1009L));
                placeholders.forEach(PagedKvCache.Sequence::close);
            }
            if(shared) cache.reserve(e,root,PREFIX);
            for(int i=0;i<batch;i++) {
                var s=shared?cache.fork(root):cache.newSequence();
                cache.reserve(e,s,shared?TAIL[i]:PREFIX+TAIL[i]);
                requests.add(s);
            }
        }
        int[] a=requests.getFirst().pages();
        var tails=new HashSet<Integer>();
        for(int b=0;b<batch;b++) {
            int[] map=requests.get(b).pages();
            check(requests.get(b).tokens()==PREFIX+TAIL[b],"bad length");
            for(int i=0;i<PREFIX/PAGE;i++) {
                check(b==0 || (map[i]==a[i])==shared,"wrong sharing");
                if(shared) check(map[i]==root.pages()[i],"wrong prefix");
            }
            for(int i=PREFIX/PAGE;i<map.length;i++) check(tails.add(map[i]),"alias in suffix");
        }
        check(cache.stats().shared()==(shared?PREFIX/PAGE:0),"incorrect shared page count "+cache.stats());
    }
    static final class Fixture {
        final GpuDevice d;
        final AttentionF16 stock,flash;
        final PagedKvCache cache;
        final PagedKvCache.Sequence root;
        final List<PagedKvCache.Sequence> requests;
        final boolean eligible;
        final int batch;
        final GpuBuffer q,out,transposed,prefixO,lse;
        final GpuComputePipeline move,merge;
        final byte[] params;
        final AttentionF16.Shape prefixShape;
        Fixture(GpuDevice d,AttentionF16 stock,AttentionF16 flash,PagedKvCache cache,PagedKvCache.Sequence root,
                List<PagedKvCache.Sequence> requests,boolean shared,GpuBuffer q,GpuBuffer out,GpuBuffer transposed,
                GpuBuffer prefixO,GpuBuffer lse,GpuComputePipeline move,GpuComputePipeline merge) {
            this.d=d;this.stock=stock;this.flash=flash;this.cache=cache;this.root=root;this.requests=requests;
            this.batch=requests.size();this.eligible=shared && batch>1;
            this.q=q;this.out=out;this.transposed=transposed;this.prefixO=prefixO;this.lse=lse;this.move=move;this.merge=merge;
            this.params=ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putInt(batch).putInt(PREFIX).array();
            this.prefixShape=new AttentionF16.Shape(HEADS,batch,PREFIX,WIDTH,SCALE,false,KV,PREFIX);
        }
        void encode(GpuCommandEncoder e,int layer,boolean cand) throws Throwable {
            if(!cand || !eligible) { stock.encodeBatch(e,q,cache,layer,requests,out,SHAPE);return; }
            e.dispatch(move,Map.of(0,q,1,transposed),params,new Dimensions(batch*HEADS,1,1),"shared.transpose");
            try(var table=cache.table(root);var all=cache.batchTable(requests)) {
                // Call the same production paged flash encoder, with its existing LSE
                // output. Public paged and LSE overloads currently expose these separately.
                var ignored=(GpuCommandEncoder)SHARED_FLASH.invokeExact(flash,e,transposed,cache.keys(layer),cache.values(layer),
                        table,PAGE,prefixO,lse,prefixShape,(GpuBuffer)null,1);
                e.dispatch(merge,Map.of(0,q,1,cache.keys(layer),2,cache.values(layer),3,prefixO,4,lse,5,all,6,out),
                        params,new Dimensions(batch*HEADS,1,1),"shared.merge");
            }
        }
        long[] run(int layer,boolean cand) throws Throwable {
            long start=System.nanoTime();long gpu;
            try(var e=d.encoder()) { encode(e,layer,cand);gpu=finish(d,e); }
            return new long[]{gpu,System.nanoTime()-start};
        }
        String schedule(boolean cand) throws Throwable {
            try(var e=d.encoder()) {
                encode(e,0,cand);Field f=e.getClass().getDeclaredField("commands");f.setAccessible(true);
                var labels=((List<?>)f.get(e)).stream().filter(ComputeDriver.Dispatch.class::isInstance)
                        .map(ComputeDriver.Dispatch.class::cast).map(dispatch->dispatch.label()+"="+dispatch.descriptor().entryPoint()+"@"+dispatch.groups())
                        .toList();
                check(labels.size()==(cand && eligible?4:2),"unexpected dispatch schedule "+labels);
                if(cand && eligible) check(labels.get(1).contains("simdgroup") && labels.get(2).contains("combine"),labels.toString());
                return labels.toString();
            }
        }
    }
    static int base(int[] map,int token,int kv) {
        return ((map[token/PAGE]*KV+kv)*PAGE+token%PAGE)*WIDTH;
    }
    static double[][] oracle(byte[] q,byte[] k,byte[] v,int[][] maps) {
        double[][] outputs=new double[maps.length][HEADS*WIDTH];
        for(int b=0;b<maps.length;b++) {
            for(int h=0;h<HEADS;h++) {
                int qr=(b*HEADS+h)*WIDTH;
                int hr=h*WIDTH;
                double denom=0;
                for(int t=0;t<PREFIX+TAIL[b];t++) {
                    int pos=base(maps[b],t,h/4),dot=0;
                    for(int c=0;c<WIDTH;c++) dot+=q[qr+c]*k[pos+c];
                    double w=Math.exp(dot*(double)SCALE/(32*128));
                    denom+=w;
                    for(int c=0;c<WIDTH;c++) outputs[b][hr+c]+=w*v[pos+c];
                }
                for(int c=0;c<WIDTH;c++) outputs[b][hr+c]/=denom*128;
            }
        }
        return outputs;
    }
    static double[] error(byte[] data,double[][] truth,boolean approximate) {
        var buffer=ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        double max=0,sum=0,ratio=0;
        for(double[] row:truth) for(double expected:row) {
            float actual=Float.float16ToFloat(buffer.getShort());
            double halfUlp=0.5*Math.scalb(1.0,Math.max(-14,Math.getExponent(Math.abs(actual)))-10);
            double diff=Math.abs(actual-expected),limit=halfUlp+(approximate?0.00055:0.000015);
            max=Math.max(max,diff);sum+=diff*diff;ratio=Math.max(ratio,diff/limit);
            check(Double.isFinite(diff) && diff<=limit,"CPU reference mismatch: "+actual+" vs "+expected+" limit "+limit);
        }
        return new double[]{max,Math.sqrt(sum/(data.length/2)),ratio};
    }
    static void saveMap(Path dir,int[][] maps) throws IOException {
        try(var out=Files.newBufferedWriter(dir.resolve("pages.csv"))) {
            out.write("request,page,physical\n");
            for(int b=0;b<maps.length;b++) for(int i=0;i<maps[b].length;i++) out.write(b+","+i+","+maps[b][i]+"\n");
        }
    }
    public static void main(String[] args) throws Throwable {
        Path dir=Path.of(args[0]);int seed=Integer.parseInt(args[1]);
        String name=args[2];int batch=name.equals("single")?1:4;
        boolean shared=!name.equals("unrelated");boolean shuffle=seed==2;
        int pages=(shared?1:batch)*(PREFIX/PAGE);
        for(int i=0;i<batch;i++) pages+=Math.ceilDiv(TAIL[i],PAGE);
        int n=batch*HEADS*WIDTH;
        byte[] query=new byte[n];new Random(11999L*seed).nextBytes(query);
        var bundle=new KernelBundle("step22.sharedprefix","1",Map.of(Backend.METAL,new KernelBundle.Executable(
                KernelBundle.Format.MSL_SOURCE,Files.readAllBytes(Path.of(args[3])))));
        try(var d=new MetalProvider().adapters().getFirst().open();
            var stock=AttentionF16.create(d,Precision.FP16);var flash=AttentionF16.create(d,Precision.FP32);
            var cache=PagedKvCache.create(d,new PagedKvCache.Config(LAYERS,KV,WIDTH,PAGE,pages));
            var root=cache.newSequence();var q=alloc(d,n*2);var out=alloc(d,n*2);var transposed=alloc(d,n*2);
            var prefixO=alloc(d,n*4);var lse=alloc(d,batch*HEADS*4);
            var move=pipe(d,bundle,"transpose_queries",128,Access.READ,Access.WRITE);
            var merge=pipe(d,bundle,"merge_private",32,Access.READ,Access.READ,Access.READ,Access.READ,Access.READ,Access.READ,Access.WRITE);
            var times=new PrintWriter(Files.newBufferedWriter(dir.resolve("rounds.csv")));
            var checks=new PrintWriter(Files.newBufferedWriter(dir.resolve("checks.csv")))) {
            check(d.adapter().coreCount()==40 && d.adapter().name().equals("Apple M4 Max"),"unexpected adapter");
            var requests=new ArrayList<PagedKvCache.Sequence>();
            arrange(d,cache,pages,shuffle,seed,shared,requests,root,batch);
            int[][] maps=requests.stream().map(PagedKvCache.Sequence::pages).toArray(int[][]::new);
            saveMap(dir,maps);
            var f=new Fixture(d,stock,flash,cache,root,requests,shared,q,out,transposed,prefixO,lse,move,merge);
            uploadBytes(d,q,query,true);
            double[][][] refs=new double[LAYERS][][];
            for(int layer=0;layer<LAYERS;layer++) {
                int words=pages*PAGE*KV*WIDTH;
                byte[] keys=new byte[words],values=new byte[words];
                new Random(941L+seed*931L+layer).nextBytes(keys);
                new Random(3323L+seed*113L+layer).nextBytes(values);
                for(int b=0;b<batch;b++) for(int h=0;h<KV;h++) {
                    int addr=base(maps[b],PREFIX,h);
                    for(int c=0;c<WIDTH;c++) keys[addr+c]=(byte)(query[(b*HEADS+4*h)*WIDTH+c]>=0?127:-127);
                }
                uploadBytes(d,cache.keys(layer),keys,false);uploadBytes(d,cache.values(layer),values,false);
                refs[layer]=oracle(query,keys,values,maps);
            }
            Files.writeString(dir.resolve("routes.txt"),"stock "+f.schedule(false)+"\nselected "+f.schedule(true)+"\n"+cache.stats()+"\n");
            times.println("seed,case,round,slot,arm,layer,gpu_ns,wall_ns");times.flush();
            for(int round=-2;round<12;round++) {
                for(int slot=0;slot<2;slot++) {
                    boolean cand=((round+slot+seed)&1)==0;
                    for(int j=0;j<LAYERS;j++) {
                        int layer=(j+round+2)&1;
                        long[] ns=f.run(layer,cand);
                        check(ns[0]>0 && ns[1]>=ns[0],"bad timing");
                        times.printf(Locale.ROOT,"%d,%s,%d,%d,%s,%d,%d,%d%n",seed,name,round,slot,cand?"candidate":"stock",layer,ns[0],ns[1]);
                    }
                }
                times.flush();
            }
            checks.println("seed,case,layer,arm,values,max_abs,rms,max_fraction,changed_from_stock,sha256");
            for(int layer=0;layer<LAYERS;layer++) {
                byte[] baseline=null;
                for(int a=0;a<2;a++) {
                    f.run(layer,a==1);byte[] data=read(d,out);double[] e=error(data,refs[layer],a==1 && f.eligible);
                    if(a==0) baseline=data;
                    int diff=0;for(int i=0;i<n;i++) if(baseline[2*i]!=data[2*i] || baseline[2*i+1]!=data[2*i+1]) diff++;
                    if(!f.eligible) check(diff==0,"fallback mismatch");
                    String arm=a==0?"stock":"candidate";
                    checks.printf(Locale.ROOT,"%d,%s,%d,%s,%d,%.9g,%.9g,%.7g,%d,%s%n",seed,name,layer,arm,n,e[0],e[1],e[2],diff,hash(data));
                    checks.flush();Files.write(dir.resolve("layer"+layer+"-"+arm+".f16"),data);
                }
            }
            requests.forEach(PagedKvCache.Sequence::close);
            System.out.println("PASS "+seed+" "+name);
        }
    }
}
