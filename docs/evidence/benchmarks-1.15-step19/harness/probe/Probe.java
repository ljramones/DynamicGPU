package org.dynamisengine.gpu.primitives;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.metal.MetalProvider;
import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.time.Duration;
import java.security.MessageDigest;
import java.util.*;

public final class Probe {
    static final int H = 32, K = 8, D = 128, P = 64, KD = K * D;
    static final int[] WIDTH = {128, 256, 128, 256};
    static final int[][] ORDER = {{0,1,3,2}, {1,2,0,3}, {2,3,1,0}, {3,0,2,1}};
    static final float SCALE = (float)(1 / Math.sqrt(D));
    static final Duration WAIT = Duration.ofSeconds(120);
    static final short[] HALF = new short[256];
    static { for (int i=0;i<256;i++) HALF[i]=Float.floatToFloat16((byte)i/128f); }

    static GpuBuffer allocate(GpuDevice d, int n) {
        return d.allocate(new BufferDescriptor(n, EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE, BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
    }
    static long finish(GpuDevice d, GpuCommandEncoder e) {
        try (var s=d.queue().submit(e)) {
            if (!s.await(WAIT)) throw new IllegalStateException("submission timeout");
            return s.gpuTime().orElseThrow().toNanos();
        }
    }
    static void upload(GpuDevice d,GpuBuffer b,byte[] bytes) {
        try(var e=d.encoder()) { e.upload(b,bytes); finish(d,e); }
    }
    static byte[] read(GpuDevice d,GpuBuffer b) {
        try(var e=d.encoder()) { var r=e.download(b); finish(d,e); return r.bytes(); }
    }
    static void put(byte[] b,int i,byte value) {
        short x=HALF[value&255];b[2*i]=(byte)x;b[2*i+1]=(byte)(x>>>8);
    }
    static double[][] references(int[] lengths,byte[] query,byte[] key,byte[] value) {
        double[][] result=new double[lengths.length][H*D];
        for(int h=0;h<H;h++) {
            double denominator=0; double[] sums=new double[D]; int next=0;
            for(int t=0;t<lengths[lengths.length-1];t++) {
                int off=t*KD+(h/4)*D;
                int dot=0; for(int c=0;c<D;c++)dot+=query[h*D+c]*key[off+c];
                double weight=Math.exp(dot*(double)SCALE/(128*128));
                denominator+=weight;
                for(int c=0;c<D;c++)sums[c]+=weight*value[off+c];
                if(t+1==lengths[next]) {
                    for(int c=0;c<D;c++)result[next][h*D+c]=sums[c]/denominator/128;
                    next++;
                }
            }
        }
        return result;
    }
    static AttentionF16.Shape shape(int length) { return new AttentionF16.Shape(H,1,length,D,SCALE,true,K,length); }
    static double error(byte[] data,double[] ref) {
        ShortBuffer b=ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer();
        double worst=0;
        for(int i=0;i<ref.length;i++){
            short bits=b.get(i); float actual=Float.float16ToFloat(bits);
            // CPU gate: error up to half the local FP16 spacing plus a 3e-6 allowance for FP32 attention work.
            double half=0.5*Math.scalb(1,Math.max(-14,Math.getExponent(Math.abs(actual)))-10);
            double e=Math.abs(actual-ref[i]);worst=Math.max(worst,e);
            if(!Double.isFinite(e)||e>half+3e-6)throw new AssertionError("CPU mismatch at "+i+" actual="+actual+" ref="+ref[i]+" e="+e+" halfUlp="+half);
        }
        return worst;
    }
    static int differences(byte[] a,byte[] b) {
        int n=0;for(int i=0;i<a.length;i+=2)if(a[i]!=b[i]||a[i+1]!=b[i+1])n++;return n;
    }
    static void suite(GpuDevice d,AttentionF16[] arms,AttentionF16 stock,int fork,boolean fragment,boolean deep,
            PrintWriter times,PrintWriter checks) throws Exception {
        int first=deep?32768:4096; int[] fixed=new int[129]; for(int i=0;i<fixed.length;i++) fixed[i]=first+i;
        int max=fixed[fixed.length-1], count=Math.ceilDiv(max,P), layers=deep?2:8;
        String layout=fragment?"fragmented":"linear";
        byte[] query=new byte[H*D], key=new byte[max*KD], value=new byte[max*KD];
        var rng=new Random(8319L+fork);
        rng.nextBytes(query);rng.nextBytes(key);rng.nextBytes(value);
        byte[] qbytes=new byte[2*query.length];for(int i=0;i<query.length;i++)put(qbytes,i,query[i]);
        try (var cache=PagedKvCache.create(d,new PagedKvCache.Config(layers,K,D,P,count*(fragment?2:1)));
                var seq=cache.newSequence();var other=cache.newSequence();var q=allocate(d,qbytes.length);var o=allocate(d,qbytes.length)) {
            try(var e=d.encoder()){
                for(int i=0;i<count;i++){
                    cache.reserve(e,seq,Math.min(P,max-i*P));
                    if(fragment) cache.reserve(e,other,P);
                }
            }
            int[] pages=seq.pages();
            if(pages.length!=count)throw new AssertionError("page count");
            for(int i=0;i<count;i++)if(pages[i]!=i*(fragment?2:1))throw new AssertionError("physical page "+i+" -> "+pages[i]);
            upload(d,q,qbytes);
            for (int which=0;which<2;which++){
                byte[] packed=new byte[Math.toIntExact(cache.config().poolBytes())];
                Arrays.fill(packed,(byte)0x7e); // all unused / foreign locations contain FP16 NaNs
                byte[] input=which==0?key:value;
                for(int t=0;t<max;t++)for(int h=0;h<K;h++){
                    int at=((pages[t/P]*K+h)*P+t%P)*D;
                    int from=t*KD+h*D;
                    for(int c=0;c<D;c++)put(packed,at+c,input[from+c]);
                }
                for(int l=0;l<layers;l++)upload(d,which==0?cache.keys(l):cache.values(l),packed);
            }
            System.out.println("Checking fork "+fork+" "+layout+" max="+max+" layers="+layers);
            double[][] refs=references(fixed,query,key,value);
            for(int ix=0;ix<fixed.length;ix++) {
                int length=fixed[ix]; byte[][] answers=new byte[3][];
                for(int a=0;a<3;a++){
                    try(var e=d.encoder()){arms[a].encode(e,q,cache,0,seq,o,shape(length));finish(d,e);}
                    answers[a]=read(d,o);
                    double err=error(answers[a],refs[ix]);
                    int differences=differences(answers[a],answers[0]);
                    if((a==1 || !deep) && differences!=0)throw new AssertionError("exact route changed "+length+" arm="+a);
                    checks.printf(Locale.ROOT,"%d,%s,%d,%d,%d,%d,%.10g,%s%n",fork,layout,length,a,differences,H*D,err,
                        HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(answers[a])));
                }
            }
            checks.flush();
            var orders=new int[][]{{0,1,2},{2,1,0},{1,2,0},{0,2,1},{1,0,2},{2,0,1}};
            for(int round=-1;round<6;round++) {
                var order=orders[Math.floorMod(round+(fork==2?3:0),6)];
                for(int slot=0;slot<3;slot++) {
                    int a=order[slot]; long totalGpu=0,totalWall=0;
                    for(int length=first+1;length<=first+128;length++) {
                        long start=System.nanoTime();
                        try(var enc=d.encoder()){
                            for(int layer=0;layer<layers;layer++) arms[a].encode(enc,q,cache,layer,seq,o,shape(length));
                            totalGpu+=finish(d,enc);
                        }
                        totalWall+=System.nanoTime()-start;
                    }
                    if(round>=0)times.printf("%d,%s,%d,%d,%d,%d,%d,%d,%d%n",fork,layout,first,layers,round,slot,a,totalGpu,totalWall);
                    times.flush();
                }
            }
        }
    }
    public static void main(String[] args) throws Exception {
        Path dir=Path.of(args[0]); int fork=Integer.parseInt(args[1]); Files.createDirectories(dir);
        try(var device=new MetalProvider().adapters().getFirst().open();
                var stock=AttentionF16.create(device,Precision.FP16);var exact=AttentionF16.create(device,Precision.FP16);var wide=AttentionF16.create(device,Precision.FP16);
                var times=new PrintWriter(Files.newBufferedWriter(dir.resolve("timings.csv")));
                var checks=new PrintWriter(Files.newBufferedWriter(dir.resolve("checks.csv")))){
            times.println("fork,layout,depth,layers,round,slot,arm,gpu_ns,wall_ns");
            checks.println("fork,layout,keys,arm,changed_half_values,values,max_absolute_cpu_error,sha256");
            var arms=new AttentionF16[]{stock,exact,wide};
            for(int a=0;a<3;a++){var method=AttentionF16.class.getDeclaredMethod("step19RouteForBenchmark",int.class);method.setAccessible(true);method.invoke(arms[a],a);}
            for(boolean deep:new boolean[]{false,true}) for(boolean fragment:new boolean[]{fork%2==0,fork%2!=0}) {
                suite(device,arms,stock,fork,fragment,deep,times,checks); System.gc();
            }
            if(times.checkError()||checks.checkError())throw new IOException("CSV write failed");
        }
    }
}
