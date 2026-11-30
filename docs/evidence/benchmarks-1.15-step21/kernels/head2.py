"""Construct the conditional two-head experiment while retaining the standard recording fallback."""
from pathlib import Path
import os,subprocess,shutil,json
from build import ROOT,NS,sha,write,git
ENTRY='attn_decode_wave_128_head2'
def replace(s,old,new,n=1):
    assert s.count(old)==n,old
    return s.replace(old,new)
def source_shader(repo):
    slang=repo/'dynamis-gpu-primitives/src/main/slang'
    f=slang/'attn_decode_body.slang'
    s=f.read_text()
    s=replace(s,'#ifdef SPECIALIZE_FULL_256\n// Both instantiations','''#ifdef PAIR_QUERY_HEADS
// Each x group covers two of the four query heads. A mutated recording can pass conventional
// parameters and geometry; its fallback still handles up to the original four rows.
#define CHUNK_KEYS(n) (n)
#define KEY_VALID(x) (x)
#define KEY_OUTSIDE(x) (x)
#define ACTIVE_TIER (twoHeads ? 2u : ROW_TIER)
void decodeHeadPair<let twoHeads : bool>(uint3 group, uint3 local)
#elif defined(SPECIALIZE_FULL_256)
// Both instantiations''')
    s=replace(s,'{\n    uint t = local.x, kvHead = group.y, split = group.z, seq = group.x;', '''{
#ifdef PAIR_QUERY_HEADS
    uint t = local.x, kvHead = group.y, split = group.z, seq = twoHeads ? 0u : group.x;
#else
#define ACTIVE_TIER ROW_TIER
    uint t = local.x, kvHead = group.y, split = group.z, seq = group.x;
#endif''')
    s=replace(s,'min(hpk * p.queries, ROW_TIER)','min(hpk * p.queries, ACTIVE_TIER)')
    s=replace(s,'    uint d2 = p.headDim / 2, offset = keys - p.queries;', '''#ifdef PAIR_QUERY_HEADS
    if (twoHeads) rowBase += 2u * group.x;
#endif
    uint d2 = p.headDim / 2, offset = keys - p.queries;''')
    s=replace(s,'    uint sk = chunk;', '''#ifdef PAIR_QUERY_HEADS
    if (twoHeads) chunk = 256u;
#endif
    uint sk = chunk;''')
    s=replace(s,'e < ROW_TIER * D2','e < ACTIVE_TIER * D2')
    s=replace(s,'if (r < ROW_TIER)','if (r < ACTIVE_TIER)')
    s+='''

#ifdef PAIR_QUERY_HEADS
[shader("compute")]
[numthreads(128, 1, 1)]
void ENTRY(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    // The main pass marks a two-group grid with rowBlocks=0. The combine always receives
    // its conventional row grid. A freshly encoded ordinary parameter block can be replayed
    // on this pipeline and restores ordinary addressing, including sequence-based group.x.
    bool paired = p.rowBlocks == 0u && p.batch == 0u && p.queries == 1u && p.heads == 32u
        && p.kvHeads == 8u && p.headDim == 128u && p.pageSize == 64u && p.lengthGroup == 0u
        && p.causal != 0u && p.splitKeys == 256u;
    if (paired)
    {
        if (group.x < 2u) decodeHeadPair<true>(group, local);
    }
    else if (group.x < max(p.batch, 1u))
    {
        decodeHeadPair<false>(group, local);
    }
}
#endif
'''
    f.write_text(s)
    (slang/(ENTRY+'.slang')).write_text('#define WAVE_ROWS 1\n#define DMAX 128\n#define OUT_F32 0\n#define PAIR_QUERY_HEADS 1\n#define ENTRY '+ENTRY+'\n#include "attn_decode_body.slang"\n')
    f=slang/'kernels.list';stock='attn_decode_wave_128_full256';before=f'{stock} {stock}.slang {stock}\n'
    f.write_text(replace(f.read_text(),before,before+f'{ENTRY} {ENTRY}.slang {ENTRY}\n'))
def source_java(kind,java):
    s=java.read_text()
    s=replace(s,'    private boolean fullPartitionUnsupported;','''    private boolean fullPartitionUnsupported;
    private GpuComputePipeline headPair;
    private boolean headPairUnsupported;
    // rowBlocks is unused by the main decode pass. Zero is its two-group x-grid marker.
    private static final int HEAD_PAIR_GRID_OFFSET =
            GemmF16.KERNELS.parameterOffsets("attn_decode_wave_128").get("rowBlocks");

    private GpuComputePipeline headPairPipeline() {
        if (headPair == null && !headPairUnsupported) {
            try {
                headPair = device.pipeline(GemmF16.KERNELS.pipeline("attn_decode_wave_128_head2", DECODE_ACCESSES,
                        Set.of(GpuCapabilities.FP32), Set.of(GpuCapabilities.SUBGROUP_ARITHMETIC),
                        Map.of("ROW_TIER", 4, "USE_LENGTHS", 0)));
            } catch (ComputeException e) {
                if (e.code() != ComputeException.Code.UNSUPPORTED) throw e;
                headPairUnsupported = true;
            }
        }
        return headPair;
    }''')
    flag=' && STEP21_ROUTE.get() == 4' if kind=='bench2' else ''
    s=replace(s,'        var full = longDecode ? fullPartitionPipeline() : null;',f'''        boolean pairedHeads = longDecode && s.keys() >= 4_097 && s.keys() <= 4_224{flag};
        var pairs = pairedHeads ? headPairPipeline() : null;
        var full = longDecode && !pairedHeads ? fullPartitionPipeline() : null;''')
    old='''                var pipeline = full != null ? full : decodePipeline(variant, s.heads() / s.kvHeads() * s.queries(), lengths != null);
                String label = full != null ? "attention.decode.exact256" : "attention.decode";
                encoder.dispatch(pipeline, Map.of(0, q, 1, k, 2, v, 3, o, 4, partial, 5, table, 6, lens), params,
                        new Dimensions(1, s.kvHeads(), splits), label);'''
    new='''                var pipeline = full != null ? full : decodePipeline(variant, s.heads() / s.kvHeads() * s.queries(), lengths != null);
                String label = full != null ? "attention.decode.exact256" : "attention.decode";
                byte[] mainParams = params;
                int headGroups = 1;
                if (pairs != null) {
                    pipeline = pairs;
                    label = "attention.decode.head2";
                    headGroups = 2;
                    mainParams = params.clone();
                    java.nio.ByteBuffer.wrap(mainParams).order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt(HEAD_PAIR_GRID_OFFSET, 0);
                }
                encoder.dispatch(pipeline, Map.of(0, q, 1, k, 2, v, 3, o, 4, partial, 5, table, 6, lens), mainParams,
                        new Dimensions(headGroups, s.kvHeads(), splits), label);'''
    # Avoid creating an unused generic pipeline in the paired arm.
    new=new.replace('var pipeline = full != null ? full : decodePipeline','var pipeline = pairs != null ? pairs : full != null ? full : decodePipeline').replace('                    pipeline = pairs;\n','')
    s=replace(s,old,new)
    s=replace(s,'            resources.add(fullPartition);','            resources.add(fullPartition);\n            resources.add(headPair);')
    java.write_text(s)
def source_test(kind,repo,test):
    s=test.read_text()
    s=replace(s,'assertEquals(new Dimensions(1, 8, Math.ceilDiv(keys, keys <= 4_096 ? 128 : 256)), dispatch.groups());','''int groups = "attention.decode.head2".equals(dispatch.label()) ? 2 : 1;
            assertEquals(new Dimensions(groups, 8, Math.ceilDiv(keys, keys <= 4_096 ? 128 : 256)), dispatch.groups());''')
    if kind!='bench2':
        s=replace(s,'assertEquals("attention.decode.exact256", reproducible.call(() -> pagedDispatch(driver, device, exact, keys, 64, false)));','''assertEquals(keys >= 4_097 && keys <= 4_224 ? "attention.decode.head2" : "attention.decode.exact256",
                        reproducible.call(() -> pagedDispatch(driver, device, exact, keys, 64, false)));''')
        point='            assertEquals(1, driver.attempts.stream().filter(a -> a.equals("attn_decode_wave_128_full256/4")).count());'
        s=replace(s,point,point+'''
            assertEquals(1, driver.attempts.stream().filter(a -> a.equals("attn_decode_wave_128_head2/4")).count());''')
        s=replace(s,'if (d.entryPoint().equals("attn_decode_wave_128_full256")) {','if (d.entryPoint().equals("attn_decode_wave_128_full256") || d.entryPoint().equals("attn_decode_wave_128_head2")) {')
        s=replace(s,'assertEquals(1, driver.releasedExact);','assertEquals(2, driver.releasedExact);')
        for anchor,keys in [('assertEquals("attention.decode", pagedDispatch(driver, device, attention, 32896, 64, false));','4224')]:
            s=replace(s,anchor,anchor+'\n            assertEquals("attention.decode", pagedDispatch(driver, device, attention, '+keys+', 64, false));')
    test.write_text(s)
    f=test.with_name('MetalAttentionTest.java');t=f.read_text()
    anchor='@Test void mutatedFullPartitionRecordingMatchesOrdinaryDecode() {'
    t=replace(t,anchor,anchor+'''
        checkMutablePartitions(false);
    }

    @Test void mutatedHeadPairRecordingMatchesOrdinaryDecode() {
        checkMutablePartitions(true);
    }

    private void checkMutablePartitions(boolean headPairs) {''')
    t=replace(t,'full = stock + "_full256"','full = stock + (headPairs ? "_head2" : "_full256")')
    t=replace(t,'encoder.dispatch(candidate, bindings, initial, new Dimensions(1, kv, 3));','''int marker = kernels.parameterOffsets(stock).get("rowBlocks");
                if (headPairs) ByteBuffer.wrap(initial).order(ByteOrder.LITTLE_ENDIAN).putInt(marker, 0);
                encoder.dispatch(candidate, bindings, initial, new Dimensions(headPairs ? 2 : 1, kv, 3));''')
    t=replace(t,'                        command.parameters(0, p).groups(0, grid);','''                        byte[] candidateParams = p.clone();
                        boolean two = headPairs && c[1] == 256 && c[2] == 32 && c[3] == 1 && c[4] == 64 && c[5] != 0;
                        if (two) ByteBuffer.wrap(candidateParams).order(ByteOrder.LITTLE_ENDIAN).putInt(marker, 0);
                        // Poison prior output so a missing half-head group cannot inherit the previous result.
                        if (headPairs) {
                            byte[] poison = new byte[partBytes];
                            Arrays.fill(poison, (byte)0x7e);
                            try (var initPart = device.encoder()) {
                                initPart.upload(pp, poison);
                                try (var sub = device.queue().submit(initPart)) { assertTrue(sub.await(WAIT)); }
                            }
                        }
                        command.parameters(0, candidateParams).groups(0, two ? new Dimensions(2, kv, splits) : grid);''')
    f.write_text(t)
def compile_kernels(kind,repo):
    module=Path('dynamis-gpu-primitives/src/main/resources')/NS/'kernels'
    first=ROOT/'source/bench2'
    if kind=='bench2':
        # Generate every resource using the repository script. Reject any unnoticed drift in the other binaries.
        pkg=ROOT/'packages'/kind;log=pkg/'shader-build.log'
        env=dict(os.environ,VULKAN_SDK=str(Path.home()/'VulkanSDK/1.4.341.0/macOS'),MAVEN_ARGS='-Dmaven.repo.local=/private/tmp/step18-joint/m2')
        with log.open('w') as out:p=subprocess.run(['sh','scripts/build-slang-kernels.sh'],cwd=repo,env=env,stdout=out,stderr=subprocess.STDOUT)
        write(pkg/'shader-build.json',dict(exit=p.returncode,command=['sh','scripts/build-slang-kernels.sh'],log_sha256=sha(log)))
        if p.returncode:raise RuntimeError(str(log)+' '+log.read_text()[-1000:])
        changed=[s for s in git(repo,'diff','--name-only').splitlines() if '/resources/' in s]
        assert changed==[str(module/'kernels.properties')],changed
    else:
        for f in ['kernels.properties',ENTRY+'.spv',ENTRY+'.metal']:shutil.copy2(first/module/f,repo/module/f)
        for f in ['attn_decode_body.slang','kernels.list',ENTRY+'.slang']:
            suffix=Path('dynamis-gpu-primitives/src/main/slang')/f
            assert sha(first/suffix)==sha(repo/suffix)
def implement(kind,repo,java,test):
    source_shader(repo);source_java(kind,java);source_test(kind,repo,test);compile_kernels(kind,repo)
