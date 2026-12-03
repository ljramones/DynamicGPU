"""Compile a CPU-side observer of bound Metal pipeline entry points and physical dispatch grids."""
import hashlib,json,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
p=Path('/private/tmp/step21-handoff/dynamis-gpu-metal/src/main/native')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
s=(p/'dynamis_metal.m').read_text()
def edit(old,new):
    global s
    if s.count(old)!=1:raise ValueError(old)
    s=s.replace(old,new)
old='struct DGPipeline { id<MTLComputePipelineState> pipeline; };'
edit(old, 'struct DGPipeline { id<MTLComputePipelineState> pipeline; int route20; };\n'+(d/'observe.m.inc').read_text())
old='v->pipeline = p; return v;'
edit(old, 'v->pipeline = p; v->route20 = !strcmp(entry,"attn_decode_wave_128_head2")?4:!strcmp(entry,"attn_decode_wave_128_full256")?2:!strcmp(entry,"attn_decode_wave_128")?1:!strcmp(entry,"attn_combine")?3:0; return v;')
for prefix,call in [
 ('int dg_compute_begin(DGBatch *b, DGPipeline *p)','s20_pipeline(p->route20);'),
 ('int dg_compute_label(DGBatch *b, const char *label)','s20_label(label);'),
 ('int dg_compute_parameters(DGBatch *b, const void *data, uint64_t bytes, uint32_t slot)','s20_params(data,bytes);'),
 ('int dg_compute_dispatch(DGBatch *b, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx, uint32_t ly, uint32_t lz)','s20_grid(gx,gy,gz,lx,ly,lz);')]:
 old=prefix+' { START';edit(old,old+' '+call)
src=d/'dynamis_metal.m';src.write_text(s)
lib=d/'libstep21observe.dylib'
cmd=['xcrun','clang','-std=c11','-fno-objc-arc','-fblocks','-dynamiclib','-mmacosx-version-min=13.0','-framework','Foundation','-framework','Metal','-framework','IOKit','-I'+str(p),str(src),'-o',str(lib)]
subprocess.run(cmd,check=True)
c=d/'classes';c.mkdir(exist_ok=True)
cp=json.loads(Path('/private/tmp/step20-kernels/subsets/only24/package/arms.json').read_text())['stock']
subprocess.run(['javac','--release','25','-cp',':'.join(cp),'-d',str(c),str(d/'Observe.java')],check=True)
(d/'build.json').write_text(json.dumps(dict(source=str(p/'dynamis_metal.m'),source_sha=sha(p/'dynamis_metal.m'),compiler=cmd,inputs={str(f):sha(f) for f in [d/'observe.m.inc',src,lib,d/'Observe.java',c/'Observe.class']}),indent=2)+'\n')
