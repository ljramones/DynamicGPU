"""Prepare a deterministic 4K attn oracle, live public encoder and isolated timing worker."""
from pathlib import Path
import json,subprocess,shutil,hashlib
r=Path(__file__).resolve().parent
s=Path('/private/tmp/step20-kernels/Step20Probe.java').read_text().replace('class Step20Probe','class Step21Probe')
s=s.replace('MAX = 33_281','MAX = 4_225').replace('int[] DEPTHS = {24_574, 32_768, 32_896, 33_024, 33_152}','int[] DEPTHS = {4096}')
i=s.index('        return java.util.stream.IntStream.concat(');j=s.index('\n    }',i)
s=s[:i]+'        return java.util.stream.IntStream.rangeClosed(4096,4225).toArray();'+s[j:]
i=s.index('        return candidate ?');j=s.index('\n',i);s=s[:i]+'        return candidate && keys >= 4097 && keys <= 4224;'+s[j:]
s=s.replace('static final int MAX', 'static boolean headPairs;\n    static final int MAX')
s=s.replace('var kernel="attn_decode_wave_128"+(exact?"_full256":""); int splits=Math.ceilDiv(keys,256);','var kernel="attn_decode_wave_128"+(exact ? (headPairs ? "_head2" : "_full256") : ""); int width=keys<=4096 ? 128 : 256; int splits=Math.ceilDiv(keys,width);')
s=s.replace('exact?"attention.decode.exact256":"attention.decode"','exact?(headPairs?"attention.decode.head2":"attention.decode.exact256"):"attention.decode"')
s=s.replace('new Dimensions(1,K,splits)', 'new Dimensions(exact && headPairs ? 2 : 1,K,splits)').replace('parameter(cmd,"splitKeys")!=256','parameter(cmd,"splitKeys")!=width')
s=s.replace('int initial=33_280','int initial=4_224').replace('33_280,33_025,33_024,33_023,32_897,32_896,32_768,24_703,24_702,24_577,24_576,24_575,24_574,33_280','4224,4225,4223,4161,4160,4098,4097,4224')
s=s.replace('if(a.length!=5)', 'if(a.length!=6)').replace('Path dir=Path.of(a[0]);','headPairs = a[5].equals("group4");\n        Path dir=Path.of(a[0]);')
i=s.index('                int first=Integer.parseInt(line);')
j=s.index('            }\n        }\n    }\n    public static void main(',i)
s=s[:i]+'''                boolean prof = line.startsWith("profile");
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
'''+s[j:]
(r/'Step21Probe.java').write_text(s)
shutil.copy2('/private/tmp/step19-kernels/qualification/exact-rc/qualified-source/dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/MetalAttentionTest.java',r/'MetalAttentionTest.java')
# The prior raw-recording check's test setup and independent FP32 oracle are preserved.
t=Path('/private/tmp/step20-kernels/classes')
cp=json.loads(Path('/private/tmp/step20-kernels/subsets/only24/package/arms.json').read_text())['exact']
extra=json.loads(Path('/private/tmp/step20-kernels/testcp.json').read_text())
classes=r/'classes';classes.mkdir(exist_ok=True)
subprocess.run(['javac','-g','--release','25','-cp',':'.join(cp+extra),'-d',str(classes),str(r/'Step21Probe.java')],check=True)
