"""GGUF header: architecture, dimensions and the per-role tensor quantization mix. python3 gguf_info.py MODEL.gguf"""
import struct, sys, collections, json
f = open(sys.argv[1], 'rb')
magic = f.read(4); ver, = struct.unpack('<I', f.read(4)); nt, nkv = struct.unpack('<QQ', f.read(16))
def rstr(): n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf-8', 'replace')
T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def rval(t):
    if t == 8: return rstr()
    if t == 9:
        at, = struct.unpack('<I', f.read(4)); n, = struct.unpack('<Q', f.read(8))
        if at == 8: [rstr() for _ in range(n)]; return '[%d strings]' % n
        f.read(struct.calcsize('<' + T[at]) * n); return '[%d values]' % n
    fmt = '<' + T[t]; return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
kv = {}
for _ in range(nkv):
    k = rstr(); t, = struct.unpack('<I', f.read(4)); kv[k] = rval(t)
GT = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 30: 'BF16'}
mix = collections.Counter()
for _ in range(nt):
    name = rstr(); nd, = struct.unpack('<I', f.read(4)); f.read(8 * nd); t, = struct.unpack('<I', f.read(4)); f.read(8)
    mix[(name.split('.')[-2] if name.startswith('blk.') else name) + ':' + GT.get(t, str(t))] += 1
keys = [k for k in kv if not isinstance(kv[k], str) or not kv[k].startswith('[')]
print(json.dumps(dict(gguf_version=ver, tensors=nt, metadata={k: kv[k] for k in keys if not k.startswith('tokenizer')}, tensor_mix=dict(sorted(mix.items()))), indent=1))
