from pathlib import Path
import hashlib, json, subprocess
here=Path(__file__).resolve().parent
build=here/'build'
build.mkdir(exist_ok=True)
native=Path('/private/tmp/dynamisgpu-step12-qualified-final/dynamis-gpu-metal/src/main/native')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
stock=(native/'dynamis_metal.m').read_text()
def edit(old,new,n=1):
    global stock
    if stock.count(old)!=n: raise ValueError((old,stock.count(old),n))
    stock=stock.replace(old,new)
edit('struct DGBatch {','\n#include <math.h>\nstatic void s15_open(DGBatch *,int);\nstruct DGBatch {\n    int s15;')
edit('b->device = d; b->command = [[target commandBuffer] retain];','b->device = d; b->command = [[target commandBuffer] retain]; if(b->command)s15_open(b,q);')
edit('// Waits are encoded before',(here/'counters.inc').read_text()+'\n// Waits are encoded before')
def hook(method,body):
    marker=method+' { START'
    edit(marker,marker+' '+body)
hook('int dg_compute_begin(DGBatch *b, DGPipeline *p)','if(s15_begin(b)<0)return -1;')
hook('int dg_compute_label(DGBatch *b, const char *label)','s15_label(b,label);')
hook('int dg_compute_buffer(DGBatch *b, DGBuffer *buffer, uint64_t offset, uint32_t slot)','s15_binding(b,buffer,offset,slot);')
hook('int dg_compute_parameters(DGBatch *b, const void *data, uint64_t bytes, uint32_t slot)','s15_params(b,data,bytes);')
seq='if (b->samples && b->nextDispatch < b->sampleDispatches) { end_compute(b); b->nextDispatch++; }'
edit(seq,seq+' s15_end(b);',2)
edit('[b->command commit]; return 0;','s15_commit(b); [b->command commit]; return 0;')
edit('void dg_batch_release(DGBatch *b) { START if (b) {','void dg_batch_release(DGBatch *b) { START if (b) { s15_close(b);')
src=build/'dynamis_metal.m'
src.write_text(stock)
lib=build/'libstep15metal.dylib'
subprocess.run(['xcrun','clang','-std=c11','-fno-objc-arc','-fblocks','-dynamiclib','-mmacosx-version-min=13.0','-framework','Foundation','-framework','Metal','-I'+str(native),str(src),'-o',str(lib)],check=True)
orig=json.loads(Path('/private/tmp/nnjava-step14-4k/session/build/build.json').read_text())
classes=build/'classes'
classes.mkdir(exist_ok=True)
cp=orig['cp'].split(':',1)[1]
subprocess.run(['javac','-cp',cp,'-d',str(classes),str(here/'Timeline.java')],check=True)
files={p:sha(here/p) for p in ['counters.inc','prepare.py','Timeline.java','run.py','score.py'] if (here/p).exists()}
(build/'build.json').write_text(json.dumps(dict(original=orig,sources=files,native_base=sha(native/'dynamis_metal.m'),native_product=sha(lib),cp=str(classes)+':'+cp),indent=2)+'\n')
