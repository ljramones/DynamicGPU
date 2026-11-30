"""Verify the retained Step 20 package and source against its five actual conformance logs."""
from pathlib import Path
import subprocess,zipfile,shutil
from build import ROOT,PRIOR,sha,read,write,git,BASE
def prepare():
    pkg=ROOT/'packages/stock';pkg.mkdir(parents=True,exist_ok=True)
    cp=read(PRIOR/'arms.json')['exact'];src=read(PRIOR/'provenance.json')['sources']['exact']
    write(pkg/'arms.json',dict(stock=cp,exact=cp))
    write(pkg/'artifacts.json',{p:sha(p) for p in cp})
    write(pkg/'provenance.json',dict(sources=dict(exact=src),kind='stock',changed_jar_entries=[],bench_switch=False,step20_receipt=str(PRIOR/'ready.json')))
    write(pkg/'ready.json',{n+'_sha256':sha(pkg/(n+'.json')) for n in ['arms','artifacts','provenance']})
def verify():
    pkg=ROOT/'packages/stock'
    entry=read(pkg/'provenance.json')['sources']['exact'];rev=entry['revision']
    assert rev=='e07420a8fe44177602cf5a7faede20a10187a8f2'
    ret=Path('/private/tmp/step20-kernels/subsets/only24/qualification/exact')
    cp=read(pkg/'arms.json')['exact'];captured=read('/private/tmp/step20-kernels/results/verified-selection.json')
    assert sha(cp[3])==captured['jar_sha256']
    assert not git(ROOT/'source/only4','diff','--name-only',rev,BASE,'--','dynamis-gpu-primitives')
    out=ROOT/'qualification/stock';out.mkdir(exist_ok=True,parents=True)
    targets=read(ret/'profile-exits.json')
    assert set(targets)=={'portable','metal','moltenvk','lavapipe','cross'} and all(i==0 for i in targets.values())
    receipts={}
    for profile in targets:
        r=ret/'conformance'/profile/'1/result.json';q=read(r)
        assert q['revision']==rev and q['passed'] and all(q['specific'].values())
        assert q['reported']['failures']==q['reported']['errors']==q['exit_code']==0
        assert sha(r)==captured['profiles'][profile]['receipt_sha256'] and sha(r.parent/'stdout.log')==q['log_sha256']
        dest=out/'conformance'/profile/'1';dest.mkdir(parents=True,exist_ok=True)
        for file in ['result.json','stdout.log']:shutil.copy2(r.parent/file,dest/file)
        receipts[profile]=dict(inherited_step20=True,reported=q['reported'],log_sha256=q['log_sha256'],receipt_sha256=sha(r))
    with zipfile.ZipFile(cp[3]) as z:
        for n,h in captured['qualified_bytecode_sha256'].items():
            p=ret/'qualified-source/dynamis-gpu-primitives/target/classes'/n
            assert sha(p)==h and p.read_bytes()==z.read(n),n
    write(out/'profile-exits.json',targets);write(out/'verified.json',dict(source=rev,jar_sha256=sha(cp[3]),profiles=receipts,verified_against_step20_source=True,profiles_run_in_step=20))
    print('PASS retained e07420a8 source, package and five prior conformance receipts.')
if __name__=='__main__':prepare()
