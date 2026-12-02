"""Extend the Step 17 deterministic attention oracle across all 128 advancing lengths."""
from pathlib import Path
import json,subprocess
r=Path(__file__).resolve().parents[1]
src=Path('/private/tmp/step17-attention/Probe.java').read_text()
i=src.index('    static double[] reference(');j=src.index('    static AttentionF16.Shape',i)
src=src[:i]+'''    static double[][] references(int[] lengths,byte[] query,byte[] key,byte[] value) {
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
'''+src[j:]
src=src.replace('int[] fixed=deep?new int[]{32768,32769,32896}:new int[]{4096,4097,4160,4224};','int first=deep?32768:4096; int[] fixed=new int[129]; for(int i=0;i<fixed.length;i++) fixed[i]=first+i;')
start=src.index('            for(int length:fixed)')
src=src[:start]+'''            double[][] refs=references(fixed,query,key,value);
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
'''
(r/'probe/Probe.java').write_text(src)
cp=json.loads(Path('/private/tmp/step18-joint/arms.json').read_text())['both']
subprocess.run(['javac','-d',r/'probe/classes','-cp',':'.join(cp),r/'probe/Probe.java'],check=True)
