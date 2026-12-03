"""Independently check selectors' compiled instructions, changed package entries and launch provenance."""
import subprocess,zipfile
from build import ROOT,read,sha,write,BASE,git,NS
for pkg in sorted((ROOT/'packages').iterdir()):
    if not(pkg/'ready.json').is_file():continue
    meta=read(pkg/'provenance.json')
    if pkg.name=='stock':continue
    arm=read(pkg/'arms.json');repo=meta['sources']['exact']['repo'];rev=meta['sources']['exact']['revision']
    assert git(repo,'rev-parse','HEAD')==rev
    a=arm['stock'];b=arm['exact'];assert len(a)==len(b)==6 and [i for i in range(6) if a[i]!=b[i]]==[3]
    with zipfile.ZipFile(a[3]) as x, zipfile.ZipFile(b[3]) as y:
        delta=sorted(n for n in set(x.namelist())|set(y.namelist()) if n not in x.namelist() or n not in y.namelist() or x.read(n)!=y.read(n))
        assert sorted(meta['changed_jar_entries'])==delta and x.testzip() is None and y.testzip() is None
    nested='org.dynamisengine.gpu.primitives.AttentionF16$DecodeBatch'
    dis=[subprocess.check_output(['javap','-p','-s','-c','-cp',v[3],nested]) for v in (a,b)]
    assert dis[0]==dis[1]
    public=subprocess.check_output(['javap','-public','-cp',b[3],'org.dynamisengine.gpu.primitives.AttentionF16'],text=True)
    assert ('step21Route(int)' in public)==meta['bench_switch']
    write(pkg/'independent-check.json', dict(source=rev,baseline_sha256=sha(a[3]),package_sha256=sha(b[3]),changed_members=delta,nested_decodebatch_instructions_and_descriptors_identical=True,benchmark_switch_in_public_class=meta['bench_switch']))
