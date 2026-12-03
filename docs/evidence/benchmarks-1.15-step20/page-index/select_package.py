"""Produce the matching reduced-selector comparator only if 32K qualifies, 24K misses and the optional screen passes."""
from pathlib import Path
import subprocess
import zipfile
from common import ROOT,read,write,sha
r=ROOT; kernel=Path('/private/tmp/step20-kernels');result=read(r/'result.json')
if result['status']!='complete' or not result['screen_pass']:raise SystemExit('The isolated page-address screen did not pass.')
if not all(result['model_admission'].values()):raise SystemExit('The two 32K model campaigns have not qualified.')
seam=read(Path('/private/tmp/step20-model/results/seam24/summary.json'))
if seam['model_admission']:
    print(r/'package/arms.json');raise SystemExit(0)
out=r/'only32';pkg=out/'package';pkg.mkdir(parents=True,exist_ok=True)
if (pkg/'ready.json').exists():print(pkg/'arms.json');raise SystemExit(0)
combined=read(r/'package/arms.json');same=read(kernel/'subsets/only32/package/arms.json')['exact']
absolute=r/'package/artifacts.json';pins=read(absolute)
for cp in combined.values():
    for p in cp:assert sha(p)==pins[p]
for p,h in read(kernel/'subsets/only32/package/artifacts.json').items():assert sha(p)==h
assert all(same[i]==combined['stock'][i] for i in range(6) if i!=3)
source=out/'source'
subprocess.run(['git','clone','--quiet','--no-local',str(kernel/'subsets/only32/candidate'),str(source)],check=True)
base=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip();assert base=='9af5ac4a38e66d9cbfbe1b8ccaf2ae11087208e8'
subprocess.run(['git','-C',str(source),'switch','--quiet','-c','perf/step20-literal-page-only32'],check=True)
subprocess.run(['git','-C',str(source),'apply',str(r/'source.patch')],check=True)
j=pkg/'literal64-only32.jar'
api='org/dynamisengine/gpu/primitives/kernels/'
with zipfile.ZipFile(combined['stock'][3]) as c,zipfile.ZipFile(combined['exact'][3]) as n,zipfile.ZipFile(same[3]) as oc,zipfile.ZipFile(j,'w') as outj:
    assert c.namelist()==n.namelist() and set(c.namelist())==set(oc.namelist())
    delta={f for f in c.namelist() if c.read(f)!=n.read(f)}
    assert delta and all(f.startswith(api) for f in delta) and 'org/dynamisengine/gpu/primitives/AttentionF16.class' not in delta
    for f in delta:
        assert oc.read(f)==c.read(f)
        (source/'dynamis-gpu-primitives/src/main/resources'/f).write_bytes(n.read(f))
    for info in oc.infolist():outj.writestr(info,n.read(info.filename) if info.filename in delta else oc.read(info.filename))
with zipfile.ZipFile(same[3]) as basejar,zipfile.ZipFile(j) as c:
    assert c.testzip() is None and {n for n in c.namelist() if basejar.read(n)!=c.read(n)}==delta
subprocess.run(['git','-C',str(source),'add','dynamis-gpu-primitives'],check=True)
subprocess.run(['git','-C',str(source),'commit','--quiet','-m','Build literal-page screen with the selected 32K-only exact route'],check=True)
rev=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
cp=same.copy();cp[3]=str(j);write(pkg/'arms.json',{'stock':same,'exact':cp});write(pkg/'artifacts.json',{p:sha(p) for p in set(cp+same)})
write(pkg/'provenance.json',dict(source=dict(repo=str(source),base=base,commit=rev),shader_source_hash=sha(r/'source.patch'),combined_screen_sha256=sha(r/'result.json'),seam_sha256=sha(Path('/private/tmp/step20-model/results/seam24/summary.json')),changed_jar_entries=sorted(delta)))
write(pkg/'ready.json',dict(arms_sha256=sha(pkg/'arms.json'),artifacts_sha256=sha(pkg/'artifacts.json'),provenance_sha256=sha(pkg/'provenance.json')))
print(pkg/'arms.json')
