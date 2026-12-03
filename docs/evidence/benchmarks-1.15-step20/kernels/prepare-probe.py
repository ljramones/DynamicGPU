"""Prepare the hardware worker using the prior audited deterministic CPU fixture."""
from pathlib import Path
root=Path(__file__).parent
body=Path('/private/tmp/step19/probe/Probe.java').read_text()
s=body[:body.index('    static void suite(')].replace('public final class Probe {','public final class Step20Probe {').replace('    static final int[] WIDTH = {128, 256, 128, 256};\n','').replace('    static final int[][] ORDER = {{0,1,3,2}, {1,2,0,3}, {2,3,1,0}, {3,0,2,1}};\n','')
s+='''    static final int MAX = 33_281;
    static final int LAYERS = 2;
    static final int[] DEPTHS = {24_574, 32_768, 32_896, 33_024, 33_152};
    static int[] lengths() {
        return java.util.stream.IntStream.concat(java.util.stream.IntStream.rangeClosed(24_574, 24_703),
                java.util.stream.IntStream.rangeClosed(32_768, 33_281)).toArray();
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
        return candidate ? (keys>=24_575 && keys<=24_702 || keys>=32_769 && keys<=33_280) : keys>=32_769 && keys<=32_896;
    }
    static int parameter(org.dynamisengine.gpu.api.compute.spi.ComputeDriver.Dispatch dispatch, String name) {
        int offset = GemmF16.KERNELS.parameterOffsets(dispatch.descriptor().entryPoint()).get(name);
        return ByteBuffer.wrap(dispatch.parameters()).order(ByteOrder.LITTLE_ENDIAN).getInt(offset);
    }
    static void checkDispatch(List<org.dynamisengine.gpu.api.compute.spi.ComputeDriver.Dispatch> ds, boolean exact, int keys) {
        if (ds.size()!=2) throw new AssertionError("dispatch count "+ds.size());
        var first=ds.getFirst(); var combine=ds.getLast();
        var kernel="attn_decode_wave_128"+(exact?"_full256":""); int splits=Math.ceilDiv(keys,256);
        if (!first.label().equals(exact?"attention.decode.exact256":"attention.decode")
                || !first.descriptor().entryPoint().equals(kernel) || !combine.label().equals("attention.combine")
                || !first.groups().equals(new Dimensions(1,K,splits))) throw new AssertionError("unexpected route at "+keys);
        for (var cmd:ds) {
            if (parameter(cmd,"keys")!=keys || parameter(cmd,"splitKeys")!=256 || parameter(cmd,"splits")!=splits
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
                int initial=33_280;
                try(var e=d.encoder()){
                    at.encode(e,q,cache,0,seq,o,shape(initial));
                    checkDispatch(dispatches(e),expectExact(candidate,initial),initial);
                    try(var recording=e.record();var output=new PrintWriter(Files.newBufferedWriter(dir.resolve("replay.csv")))){
                        output.println("seed,layout,arm,visible_keys,splits,changed_fp16,output_sha256,cpu_absolute_error");
                        for(int target:new int[]{33_280,33_025,33_024,33_023,32_897,32_896,32_768,24_703,24_702,24_577,24_576,24_575,24_574,33_280}){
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
                int first=Integer.parseInt(line);
                if(Arrays.stream(DEPTHS).noneMatch(x->x==first))throw new IllegalArgumentException(line);
                long gpu=0;long start=System.nanoTime();
                for(int n=first+1;n<=first+128;n++){
                    try(var enc=d.encoder()){
                        for(int layer=0;layer<LAYERS;layer++)at.encode(enc,q,cache,layer,seq,o,shape(n));
                        gpu+=finish(d,enc);
                    }
                }
                System.out.println("TIME "+gpu+" "+(System.nanoTime()-start));System.out.flush();
            }
        }
    }
    public static void main(String[] a) throws Exception {
        if(a.length!=5)throw new IllegalArgumentException("dir seed layout arm mode");
        Path dir=Path.of(a[0]);Files.createDirectories(dir);
        serve(dir,Integer.parseInt(a[1]),a[2].equals("fragmented"),a[3].equals("exact"),a[4]);
    }
}
'''
(root/'Step20Probe.java').write_text(s)
