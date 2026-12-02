from pathlib import Path
base=Path('/private/tmp/step19-kernels/exact/dynamis-gpu-primitives/src/main/slang')
p=base/'attn_decode_body.slang'
s=p.read_text()
def sub(a,b):
    global s
    assert s.count(a)==1, a
    s=s.replace(a,b)
sub('[shader("compute")]\n[numthreads(128, 1, 1)]\nvoid ENTRY(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)', '''#ifdef SPECIALIZE_FULL_256
// Both instantiations share the FP32 arithmetic. Only a complete, unmasked workgroup
// can use fixed bounds; the tail keeps the same guards as conventional decode.
#define CHUNK_KEYS(n) (fullPartition ? 256u : (n))
#define KEY_VALID(x) (fullPartition || (x))
void decodePartition<let fullPartition : bool>(uint3 group, uint3 local)
#else
#define CHUNK_KEYS(n) (n)
#define KEY_VALID(x) (x)
[shader("compute")]
[numthreads(128, 1, 1)]
void ENTRY(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
#endif''')
sub('uint n = min(chunk, kEnd - c0);','uint n = CHUNK_KEYS(min(chunk, kEnd - c0));')
sub('ss[r * sk + j] = visible ?', 'ss[r * sk + j] = KEY_VALID(visible) ?')
sub('vw[u] = j < n ?','vw[u] = KEY_VALID(j < n) ?')
sub('if (j >= n) break;', 'if (!KEY_VALID(j < n)) break;')
s+='''\n#ifdef SPECIALIZE_FULL_256
[shader("compute")]
[numthreads(128, 1, 1)]
void ENTRY(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    // The pipeline is restricted to one causal query, no lengths, four rows per KV
    // head, and 256 keys per partition. Every key in a full range is visible.
    if (group.z < p.keys / 256u)
        decodePartition<true>(group, local);
    else
        decodePartition<false>(group, local);
}
#endif
'''
p.write_text(s)
(base/'attn_decode_wave_128_full256.slang').write_text((base/'attn_decode_wave_128.slang').read_text().replace('#define ENTRY attn_decode_wave_128','#define SPECIALIZE_FULL_256 1\n#define ENTRY attn_decode_wave_128_full256'))
p=base/'kernels.list'
s=p.read_text();line='attn_decode_wave_128 attn_decode_wave_128.slang attn_decode_wave_128'
s=s.replace(line+'\n',line+'\nattn_decode_wave_128_full256 attn_decode_wave_128_full256.slang attn_decode_wave_128_full256 metal\n')
assert 'full256' in s;p.write_text(s)
