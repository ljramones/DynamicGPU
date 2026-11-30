from pathlib import Path
import subprocess
base=Path(__file__).resolve().parent
rel=Path('dynamis-gpu-primitives/src/main/java/org/dynamisengine/gpu/primitives/AttentionF16.java')
before=subprocess.check_output(['git','-C',str(base/'exact'),'show','d8be171:'+str(rel)],text=True)
stock_split='        int[] sp = direct ? new int[]{1, s.keys()} : split(s, decode);'
stock_dispatch='''            if (decode)
                encoder.dispatch(decodePipeline(variant, s.heads() / s.kvHeads() * s.queries(), lengths != null), Map.of(0, q, 1, k, 2, v, 3, o, 4, partial, 5, table, 6, lens), params, new Dimensions(1, s.kvHeads(), splits), "attention.decode");'''
def change(source,marker,text):
    assert source.count(marker)==1,marker
    return source.replace(marker,text)
def make(arm,folder,min_keys):
    exact=arm in ('exact','crossover')
    wide=arm in ('wide','crossover')
    s=before
    s=change(s,'    private final GpuDevice device;', '''    private final GpuDevice device;
    private final boolean longMetalDecode;''')
    s=change(s,'        this.device = device; this.scores = scores; this.softmax = softmax; this.values = values;', '''        this.device = device; this.scores = scores; this.softmax = softmax; this.values = values;
        var caps = device.capabilities();
        longMetalDecode = device.adapter().backend() == Backend.METAL && "Apple M4 Max".equals(device.adapter().name())
                && device.adapter().coreCount() == 40 && caps.minSubgroupSize() == 32 && caps.maxSubgroupSize() == 32
                && caps.maxGroupThreads() >= 128 && caps.maxGroupSize().x() >= 128
                && caps.shaderFeatures().contains(GpuCapabilities.SUBGROUP_ARITHMETIC);''')
    location='    private static void checkLengths(GpuBuffer lengths, int lengthGroup, long heads) {'
    addition=f'''    private boolean longPagedDecode(Shape s, int pageSize, GpuBuffer lengths) {{
        return longMetalDecode && subgroups && pageSize == 64 && lengths == null && output() == Precision.FP16
                && s.queries() == 1 && s.heads() == 32 && s.kvHeads() == 8 && s.headDim() == 128 && s.causal()
                && s.scale() == (float) (1.0 / Math.sqrt(128.0))
                && s.keys() >= {min_keys} && s.keys() <= 32896
                && !org.dynamisengine.gpu.api.compute.kit.KitOptions.current().reproducible();
    }}

'''
    if arm=='crossover':
        addition+='''    private int benchmarkRoute;

    /** Step 19 same-model harness only. 0 uses ordinary decode, 1 tries fixed full partitions, 2 tries wide ranges. */
    public void step19RouteForBenchmark(int route) {
        if (route < 0 || route > 2) throw new IllegalArgumentException("route must be 0, 1, or 2");
        benchmarkRoute = route;
    }

'''
    if exact:
        addition+='''    private GpuComputePipeline fullPartition;
    private boolean fullPartitionUnsupported;

    private GpuComputePipeline fullPartitionPipeline() {
        if (fullPartition == null && !fullPartitionUnsupported) {
            try {
                fullPartition = device.pipeline(GemmF16.KERNELS.pipeline("attn_decode_wave_128_full256", DECODE_ACCESSES,
                        Set.of(GpuCapabilities.FP32), Set.of(GpuCapabilities.SUBGROUP_ARITHMETIC), Map.of("ROW_TIER", 4, "USE_LENGTHS", 0)));
            } catch (ComputeException e) {
                if (e.code() != ComputeException.Code.UNSUPPORTED) throw e;
                fullPartitionUnsupported = true;
            }
        }
        return fullPartition;
    }

'''
        s=change(s,'            resources.add(shortDecode);','            resources.add(fullPartition);\n            resources.add(shortDecode);')
    s=change(s,location,addition+location)
    setup='        boolean longDecode = decode && longPagedDecode(s, pageSize, lengths);\n'
    if exact:
        opt=' && benchmarkRoute == 1' if arm=='crossover' else ''
        setup+=f'        var full = longDecode{opt} ? fullPartitionPipeline() : null;\n'
    if wide:
        opt=' && benchmarkRoute == 2' if arm=='crossover' else ''
        setup+=f'        boolean wide = longDecode{opt};\n'
        setup+='''        int[] sp = wide ? new int[]{Math.ceilDiv(s.keys(), 512), 512}
                : direct ? new int[]{1, s.keys()} : split(s, decode);'''
    else: setup+=stock_split
    s=change(s,stock_split,setup)
    pipeline='decodePipeline(variant, s.heads() / s.kvHeads() * s.queries(), lengths != null)'
    if exact: pipeline='full != null ? full : '+pipeline
    label='"attention.decode"'
    if wide: label='wide ? "attention.decode.wide512" : '+label
    if exact: label='full != null ? "attention.decode.exact256" : '+label
    replacement=f'''            if (decode) {{
                var pipeline = {pipeline};
                String label = {label};
                encoder.dispatch(pipeline, Map.of(0, q, 1, k, 2, v, 3, o, 4, partial, 5, table, 6, lens), params,
                        new Dimensions(1, s.kvHeads(), splits), label);
            }}'''
    s=change(s,stock_dispatch+'\n            else',replacement+' else')
    if wide:
        marker='                        + "An empty row writes exactly zero."'
        s=change(s,marker,'''                        + "The 512-key paged decode trial combines two 256-key chunks locally before writing its partial; "
                        + "its FP32 softmax and value sums can round differently from the 256-key split. "
'''+marker)
    t=folder/rel;t.parent.mkdir(parents=True,exist_ok=True);t.write_text(s)
make('exact',base/'exact',32769);make('wide',base/'wide',32769);make('crossover',base/'crossover',32768)
