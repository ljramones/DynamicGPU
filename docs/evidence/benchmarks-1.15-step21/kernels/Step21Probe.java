package org.dynamisengine.gpu.primitives;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.metal.MetalProvider;
import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.time.Duration;
import java.security.MessageDigest;
import java.util.*;

public final class Step21Probe {
    static final int H = 32, K = 8, D = 128, P = 64, KD = K * D;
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
    static boolean headPairs;
    static final int MAX = 4_225;
    static final int LAYERS = 2;
    static final int[] DEPTHS = {4096};
    static int[] lengths() {
        return java.util.stream.IntStream.rangeClosed(4096,4225).toArray();
    }
    static List<org.dynamisengine.gpu.api.compute.spi.ComputeDriver.Dispatch> dispatches(GpuCommandEncoder e) throws Exception {
        var field = e.getClass().getDeclaredField("commands");
        field.setAccessible(true);
        var list = (List<?>)field.get(e);
        return list.stream().filter(org.dynamisengine.gpu.api.compute.spi.ComputeDriver.Dispatch.class::isInstance)
                .map(org.dynamisengine.gpu.api.compute.spi.ComputeDriver.Dispatch.class::cast).toList();
    }
    static String hash(byte[] data) throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(data));
    }
    static boolean expectExact(boolean candidate, int keys) {
        return candidate && keys >= 4097 && keys <= 4224;
    }
    static int parameter(org.dynamisengine.gpu.api.compute.spi.ComputeDriver.Dispatch dispatch, String name) {
        int offset = GemmF16.KERNELS.parameterOffsets(dispatch.descriptor().entryPoint()).get(name);
        return ByteBuffer.wrap(dispatch.parameters()).order(ByteOrder.LITTLE_ENDIAN).getInt(offset);
    }
    static void checkDispatch(List<org.dynamisengine.gpu.api.compute.spi.ComputeDriver.Dispatch> ds, boolean exact, int keys) {
        if (ds.size()!=2) throw new AssertionError("dispatch count "+ds.size());
        var first=ds.getFirst(); var combine=ds.getLast();
        var kernel="attn_decode_wave_128"+(exact ? (headPairs ? "_head2" : "_full256") : ""); int width=keys<=4096 ? 128 : 256; int splits=Math.ceilDiv(keys,width);
        if (!first.label().equals(exact?(headPairs?"attention.decode.head2":"attention.decode.exact256"):"attention.decode")
                || !first.descriptor().entryPoint().equals(kernel) || !combine.label().equals("attention.combine")
                || !first.groups().equals(new Dimensions(exact && headPairs ? 2 : 1,K,splits))) throw new AssertionError("unexpected route at "+keys);
        for (var cmd:ds) {
            if (parameter(cmd,"keys")!=keys || parameter(cmd,"splitKeys")!=width || parameter(cmd,"splits")!=splits
                    || parameter(cmd,"pageSize")!=P) throw new AssertionError("bad captured parameters at "+keys);
        }
    }
    static void serve(Path dir,int seed,boolean fragment,boolean candidate,String mode) throws Exception {
        String arm=candidate?"exact":"stock",layout=fragment?"fragmented":"linear";
        int[] lens=lengths(); int count=Math.ceilDiv(MAX,P);
        byte[] query=new byte[H*D],key=new byte[MAX*KD],value=new byte[MAX*KD];
        var rng=new Random(8320L+seed); rng.nextBytes(query);rng.nextBytes(key);rng.nextBytes(value);
        double[][] refs=references(lens,query,key,value);
        byte[] qbytes=new byte[2*query.length];for(int i=0;i<query.length;i++)put(qbytes,i,query[i]);
        try(var d=new MetalProvider().adapters().getFirst().open();
            var at=AttentionF16.create(d,Precision.FP16);
            var cache=PagedKvCache.create(d,new PagedKvCache.Config(LAYERS,K,D,P,count*(fragment?2:1)));
            var seq=cache.newSequence();var other=cache.newSequence();var q=allocate(d,qbytes.length);var o=allocate(d,qbytes.length);
            var input=new BufferedReader(new InputStreamReader(System.in))) {
            if(d.adapter().coreCount()!=40 || !"Apple M4 Max".equals(d.adapter().name()))throw new AssertionError("wrong adapter");
            try(var e=d.encoder()) {
                for(int page=0;page<count;page++){cache.reserve(e,seq,Math.min(P,MAX-page*P));if(fragment)cache.reserve(e,other,P);}
            }
            int[] pages=seq.pages();
            for(int page=0;page<count;page++)if(pages[page]!=page*(fragment?2:1))throw new AssertionError("physical map");
            upload(d,q,qbytes);
            for(int which=0;which<2;which++){
                byte[] packed=new byte[Math.toIntExact(cache.config().poolBytes())]; Arrays.fill(packed,(byte)0x7e);
                byte[] source=which==0?key:value;
                for(int t=0;t<MAX;t++)for(int h=0;h<K;h++){
                    int target=((pages[t/P]*K+h)*P+t%P)*D,from=t*KD+h*D;
                    for(int c=0;c<D;c++)put(packed,target+c,source[from+c]);
                }
                for(int layer=0;layer<LAYERS;layer++)upload(d,which==0?cache.keys(layer):cache.values(layer),packed);
            }
            if(mode.equals("replay")) {
                int initial=4_224;
                try(var e=d.encoder()){
                    at.encode(e,q,cache,0,seq,o,shape(initial));
                    checkDispatch(dispatches(e),expectExact(candidate,initial),initial);
                    try(var recording=e.record();var output=new PrintWriter(Files.newBufferedWriter(dir.resolve("replay.csv")))){
                        output.println("seed,layout,arm,visible_keys,splits,changed_fp16,output_sha256,cpu_absolute_error");
                        for(int target:new int[]{4224,4225,4223,4161,4160,4098,4097,4224}){
                            byte[] control;
                            try(var fresh=d.encoder()){
                                at.encode(fresh,q,cache,0,seq,o,shape(target));
                                var entries=dispatches(fresh);
                                checkDispatch(entries,expectExact(candidate,target),target);
                                for(int i=0;i<entries.size();i++)recording.parameters(i,entries.get(i).parameters()).groups(i,entries.get(i).groups());
                                finish(d,fresh);control=read(d,o);
                            }
                            byte[] poison=new byte[qbytes.length];Arrays.fill(poison,(byte)0x7e);upload(d,o,poison);
                            try(var s=d.queue().submit(recording)){if(!s.await(WAIT))throw new IllegalStateException("replay timeout");}
                            var result=read(d,o);int changed=differences(result,control);
                            if(changed!=0)throw new AssertionError("recorded vs ordinary "+target);
                            double err=error(result,refs[Arrays.binarySearch(lens,target)]);
                            output.printf(Locale.ROOT,"%d,%s,%s,%d,%d,%d,%s,%.9g%n",seed,layout,arm,target,Math.ceilDiv(target,256),changed,hash(result),err);
                        }
                        if(output.checkError())throw new IOException("replay CSV");
                    }
                }
                System.out.println("DONE");return;
            }
            try(var checks=new PrintWriter(Files.newBufferedWriter(dir.resolve("checks.csv")))){
                checks.println("seed,layout,arm,keys,shader,label,split_keys,groups_z,values,max_abs_cpu_error,sha256");
                for(int i=0;i<lens.length;i++){
                    int n=lens[i];org.dynamisengine.gpu.api.compute.spi.ComputeDriver.Dispatch main;
                    try(var e=d.encoder()){
                        at.encode(e,q,cache,0,seq,o,shape(n));var ds=dispatches(e);checkDispatch(ds,expectExact(candidate,n),n);main=ds.getFirst();finish(d,e);
                    }
                    var actual=read(d,o);double err=error(actual,refs[i]);
                    checks.printf(Locale.ROOT,"%d,%s,%s,%d,%s,%s,%d,%d,%d,%.10g,%s%n",seed,layout,arm,n,main.descriptor().entryPoint(),main.label(),parameter(main,"splitKeys"),main.groups().z(),H*D,err,hash(actual));
                }
                if(checks.checkError())throw new IOException("checks CSV");
            }
            System.out.println("READY");System.out.flush();
            for(String line;(line=input.readLine())!=null;){
                if(line.equals("stop"))return;
                boolean prof = line.startsWith("profile");
                int first=Integer.parseInt(line.split(" ")[1]);
                if(first!=4096)throw new IllegalArgumentException(line);
                long gpu=0, mainNs=0, combineNs=0;
                long start=System.nanoTime();
                for(int n=first+1;n<=first+128;n++){
                    try(var enc=d.encoder()){
                        if(prof)enc.profile();
                        for(int layer=0;layer<LAYERS;layer++)at.encode(enc,q,cache,layer,seq,o,shape(n));
                        try(var sub=d.queue().submit(enc)) {
                            if(!sub.await(WAIT))throw new IllegalStateException("GPU timeout");
                            gpu+=sub.gpuTime().orElseThrow().toNanos();
                            var parts = sub.dispatchTimings();
                            if(prof) {
                                if(parts.size()!=LAYERS*2)throw new AssertionError("wrong profile count "+parts.size());
                                for(int l=0;l<LAYERS;l++) {
                                    var firstJob=parts.get(2*l);var combine=parts.get(2*l+1);
                                    if(!firstJob.label().startsWith("attention.decode") || !combine.label().equals("attention.combine"))throw new AssertionError(parts);
                                    mainNs+=firstJob.time().toNanos();combineNs+=combine.time().toNanos();
                                }
                            } else if(!parts.isEmpty())throw new AssertionError("unexpected profiling");
                        }
                    }
                }
                System.out.println("TIME "+gpu+" "+(System.nanoTime()-start)+" "+mainNs+" "+combineNs);System.out.flush();
            }
        }
    }
    public static void main(String[] a) throws Exception {
        if(a.length!=6)throw new IllegalArgumentException("dir seed layout arm mode");
        headPairs = a[5].equals("group4");
        Path dir=Path.of(a[0]);Files.createDirectories(dir);
        serve(dir,Integer.parseInt(a[1]),a[2].equals("fragmented"),a[3].equals("exact"),a[4]);
    }
}
