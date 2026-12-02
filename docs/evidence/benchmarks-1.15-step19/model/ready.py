"""CPU-only preflight for all locked model campaigns. Writes a ready receipt only after every oracle and classpath passes."""
import subprocess
from pathlib import Path
from model import ROOT, KERNELS, SECOND, FROZEN, rows, read, sha, dump, now, provenance
from seal_packages import validate

validate()
cp=read(KERNELS/'crossover.json')
abi=subprocess.run(['javap','-public','-classpath',':'.join(cp),'org.dynamisengine.gpu.primitives.AttentionF16'],capture_output=True,text=True,check=True)
assert 'public void step19RouteForBenchmark(int);' in abi.stdout
native_vectors=rows(SECOND/'native-vectors.csv')
assert sorted(int(v['position']) for v in native_vectors)==list(range(32767,32896))
for v in native_vectors:
    q=SECOND/'native'/f"logits-{v['position']}.f32"
    assert q.stat().st_size==4*128256 and sha(q)==v['sha256']
scopes={}
for stage in ('legacy32','control4','resident32','independent32'):
    prov,ids=provenance(stage)
    assert len(ids)==prov['depth']+128
    scopes[stage]=dict(positions=len(ids),token_sha256=sha(prov['tokens']),blocks_per_fresh_set=len(prov['schedules'][0]))
    print('preflight',stage,flush=True)
receipt=dict(created=now(),step18_frozen_sha256=sha(FROZEN/'hashes.csv'),model_harness_manifest_sha256=sha(ROOT/'frozen.json'),
             package_manifest_inventory_sha256=sha(ROOT/'package-seal.json'),packages_provenance_sha256=sha(KERNELS/'provenance.json'),
             oracle_inventory_sha256=sha(SECOND/'native-vectors.csv'),oracle_observations=len(native_vectors),scopes=scopes)
p=ROOT/'step19-ready.json'
if p.exists():
    recorded=read(p)
    assert {k:v for k,v in recorded.items() if k!='created'}=={k:v for k,v in receipt.items() if k!='created'}
else:dump(p,receipt)
print('ready',p,sha(p),flush=True)
