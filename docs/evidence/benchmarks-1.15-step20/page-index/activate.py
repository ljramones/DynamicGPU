"""Instantiate the diagnostic shader only after both full-model admissions pass."""
from pathlib import Path
from datetime import datetime,timezone
import shutil,subprocess
from common import ROOT,read,write,sha
r=ROOT; gates={}
for n in ('legacy32','independent32'):
    p=Path('/private/tmp/step20-model/results')/n/'summary.json';g=read(p)
    gates[n]=dict(admit=bool(g['model_admission']),sha256=sha(p))
base=Path('/private/tmp/step20-kernels/candidate')
seal=read(r/'controller-pin.json')
if all(v['admit'] for v in gates.values()):
    src=r/'source'
    if not src.exists():
        subprocess.run(['git','clone','--quiet','--no-local',str(base),str(src)],check=True)
        subprocess.run(['git','-C',str(src),'switch','--quiet','-c','perf/step20-literal-page','d80143091475a2c4de9490684e01969718fa13bc'],check=True)
        path=src/'dynamis-gpu-primitives/src/main/slang/attn_decode_body.slang'
        body=path.read_text()
        initial='#define KEY_OUTSIDE(x) (!fullPartition && (x))'
        literal='''// The complete-partition dispatch guard fixes pageSize at 64, including on a replay.
#define DECODE_KV_WORD(key, pair) (fullPartition \\
    ? ((table[pageBase + (key) / 64u] * p.kvHeads + kvHead) * 64u + (key) % 64u) * d2 + (pair) \\
    : ATTN_KV_WORD(p, table, pageBase, kvHead, key, pair, d2))'''
        assert body.count(initial)==1
        body=body.replace(initial,initial+'\n'+literal)
        generic='#define KEY_OUTSIDE(x) (x)'
        assert body.count(generic)==1
        body=body.replace(generic,generic+'\n#define DECODE_KV_WORD(key, pair) ATTN_KV_WORD(p, table, pageBase, kvHead, key, pair, d2)')
        for old,new in [('ATTN_KV_WORD(p, table, pageBase, kvHead, key, 0u, d2)','DECODE_KV_WORD(key, 0u)'),
                        ('ATTN_KV_WORD(p, table, pageBase, kvHead, c0 + j, pair, d2)','DECODE_KV_WORD(c0 + j, pair)')]:
            assert body.count(old)==1;body=body.replace(old,new)
        path.write_text(body)
        subprocess.run(['git','-C',str(src),'add',str(path)],check=True)
        subprocess.run(['git','-C',str(src),'commit','--quiet','-m','Screen literal page indexing in complete 256-key attention partitions'],check=True)
    rev=subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()
    patch=r/'source.patch';patch.write_bytes(subprocess.check_output(['git','-C',str(src),'diff','d8014309',rev]))
    write(r/'source-pin.json',dict(repo=str(src),commit=rev,base='d80143091475a2c4de9490684e01969718fa13bc',source_patch=sha(patch),admission=gates))
    for p in [r/'source-pin.json',patch]:seal['frozen_inputs'][str(p)]=sha(p)
seal.update(activated=datetime.now(timezone.utc).isoformat(),model_admissions=gates)
seal['frozen_inputs'][str(r/'activate.py')]=sha(r/'activate.py')
tmp=r/'ready.tmp';write(tmp,seal);tmp.replace(r/'ready.json')
print(seal['activated'],gates)
