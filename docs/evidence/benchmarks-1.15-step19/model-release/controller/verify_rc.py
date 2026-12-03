"""Recheck every held confirmation and emit a compact, reviewable release-candidate ledger."""
from run_rc import OUT,STUDIES,HERE,ROOT,RC,read,sha,dump,rows,write,pins
from pathlib import Path
from statistics import mean
import sys,zipfile,hashlib,tempfile,shutil
pins();totals=[];summaries={}
for scope in STUDIES:
    summary=read(OUT/scope/'summary.json');d=Path(summary['attempt']);summaries[scope]=summary
    hashes=rows(d/'hashes.csv');assert len(hashes)==258
    for h in hashes:
        assert sha(d/h['arm']/f"logits-{h['position']}.f32")==h['sha256']
    assert all(sha(d/f)==v for f,v in summary['ledger_sha256'].items())
    expected_match=sum(h['sha256']==h['v2_stock_sha256']==h['v2_exact_sha256'] for h in hashes);assert expected_match==summary['vector_matches']
    rs=rows(d/'routes.csv');assert len(rs)==258 and all(r['pass_route']=='True' for r in rs)==summary['route_gate']
    pairs=rows(d/'pairs.csv') if (d/'pairs.csv').exists() else [];new=[float(p['saved_ms_token']) for p in pairs]
    if new:
        ts=rows(d/'tokens.csv');tr=rows(d/'trajectories.csv')
        assert len(ts)==1024 and len(tr)==8 and len(new)==4
        for g in tr:
            by=[r for r in ts if r['block']==g['block'] and r['arm']==g['arm']]
            assert len(by)==128 and .98<=sum(int(r['wall_ns']) for r in by)/int(g['total_ns'])<=1
        for i,pair in enumerate(pairs):
            vals={r['arm']:int(r['total_ns']) for r in tr if r['block']==pair['block']}
            assert new[i]==(vals['stock']-vals['exact'])/128e6
        assert sum(x>0 for x in new)==summary['wins'] and mean(new)==summary['mean_ms_saved']
    totals.append(dict(fixture=scope,compared_vectors=258,bitwise_matches=expected_match,route_gate=summary['route_gate'],pairs=len(new),
        wins=summary['wins'],mean_ms_saved=summary['mean_ms_saved'],gate=summary['accepted']))
write(OUT/'confirmation.csv',totals)
dump(OUT/'confirmation.json',dict(source=read(RC/'provenance.json')['sources']['exact'],package_sha256=read(RC/'provenance.json')['rc_primitive_sha256'],
     accepted=all(v['accepted'] for v in summaries.values()),fixtures=summaries))
with tempfile.TemporaryDirectory() as td:
    box=Path(td)
    def cp(src,rel):
        target=box/rel;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(src,target)
    for f in HERE.iterdir():
        if f.is_file():cp(f,Path('controller')/f.name)
    for n in ('confirmation.csv','confirmation.json'):cp(OUT/n,n)
    for scope,s in summaries.items():
        d=Path(s['attempt']);cp(d/'summary.json',Path(scope)/'summary.json')
        for f in d.glob('*.csv'):cp(f,Path(scope)/f.name)
        for a in ('exact','stock'):cp(d/a/'origins.csv',Path(scope)/a/'origins.csv')
    for n in ('ready.json','provenance.json','artifacts.json','selector.log'):cp(RC/n,Path('packages')/n)
    manifest=box/'SHA256SUMS';manifest.write_text(''.join(f'{sha(p)}  {p.relative_to(box)}\n' for p in sorted(box.rglob('*')) if p.is_file() and p!=manifest))
    z=OUT/'rc-review.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as out:
        for f in sorted(box.rglob('*')):
            if f.is_file():out.write(f,str(f.relative_to(box)))
    with zipfile.ZipFile(z) as arc:
        assert arc.testzip() is None
        for row in arc.read('SHA256SUMS').decode().splitlines():
            h,n=row.split('  ',1);assert hashlib.sha256(arc.read(n)).hexdigest()==h
print('Verified RC confirmation',sha(OUT/'confirmation.json'),z)
