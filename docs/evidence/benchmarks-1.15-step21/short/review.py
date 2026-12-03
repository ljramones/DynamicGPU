"""Independently reconstruct the 4K paired effects from raw records and hash the retained vectors."""
import argparse, csv, hashlib, json, os, tempfile, zipfile
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean
from common import ROOT, sha, read, rows, dump, specs, refs, utc

def verify(out):
    result=read(out/'summary.json');stage=result['stage']
    assert all(sha(out/n)==h for n,h in result['ledgers'].items())
    traj=rows(out/'trajectories.csv');calls=rows(out/'tokens.csv');maps=rows(out/'pages.csv');hashes=rows(out/'hashes.csv');accuracy=rows(out/'agreement.csv')
    timing={(r['fork'],r['block'],r['arm']):int(r['total_ns'])/128e6 for r in traj}
    assert len(timing)==len(traj)
    controls={}
    for depth,abc in [(4096,'ABC')]+([(32768,'DEF')] if stage=='mixed' else []):
        groups=[(f,b) for f,b,a in timing if a==abc[0]]
        assert len(groups)==(4 if stage=='mixed' else 8)
        diff=[]
        for f,b in groups:
            rowset=[r for r in traj if r['fork']==f and r['block']==b and int(r['depth'])==depth]
            assert sorted(r['arm'] for r in rowset)==sorted(abc)
            for r in rowset:
                z=sorted([k for k in calls if k['fork']==f and k['block']==b and k['arm']==r['arm']],key=lambda x:int(x['call']))
                assert [int(t['visible_keys']) for t in z]==list(range(depth+1,depth+129))
                ratio=sum(int(t['wall_ns']) for t in z)/int(r['total_ns']);assert .98<=ratio<=1
            peer=[k for k in maps if k['fork']==f and k['block']==b and int(k['depth'])==depth]
            assert len(peer)==2
            assert hashes_structural(peer,depth)
            diff.append(timing[f,b,abc[0]]-timing[f,b,abc[1]])
        reported=result['timings'][str(depth)]
        assert abs(mean(diff)-reported['mean_saved_ms'])<1e-10 and sum(x>0 for x in diff)==reported['wins']
        controls[str(depth)]=dict(min_saved_ms=min(diff),max_saved_ms=max(diff),wins=reported['wins'],n=len(diff),mean_saved_ms=mean(diff),arm_ms=[mean(timing[f,b,a] for f,b in groups) for a in abc])
    raw_positions=0
    vals={}
    for d in map(Path,result['attempts']):
        fork=str(read(d/'inputs.json')['fork'])
        for k,(role,depth) in specs(stage).items():
            folder=d/k
            if stage!='mixed' and role!='native':folder=d/'A'/('route-'+str(0 if role=='stock' else 1 if stage=='exact4' else 4))
            elif role!='native':folder=folder/'default'
            for p in range(depth-1,depth+128):
                v=folder/f'logits-{p}.f32';assert v.stat().st_size==128256*4
                vals[fork,str(depth),role,str(p)]=sha(v);raw_positions+=1
    assert len(vals)==len(hashes)==result['checked']
    misses=[]
    for r in hashes:
        key=tuple(r[c] for c in ['fork','depth','role','position'])
        h=vals[key]
        assert h==r['sha256']
        pos=int(r['position']);arm='native' if r['role']=='native' else 'stock'
        if h!=refs_cache(int(r['depth']))[arm,pos]:misses.append(key)
    failed=[r for r in accuracy if r['verdict']!='PASS'];assert len(failed)==len(result['fail_agreement']) and len(misses)==len(result['fail_hashes'])
    mapindex=defaultdict(list)
    for m in maps:mapindex[m['fork'],m['depth'],m['block']].append(m['page_ids_le'])
    good_maps=all(len(s)==2 and s[0]==s[1] for s in mapindex.values())
    assert result['maps_pass']==good_maps
    q=result['timings']['4096']
    fxs={f:mean(timing[f,b,'A']-timing[f,b,'B'] for g,b,arm in timing if g==f and arm=='A') for f in {k[0] for k in timing}}
    passed=not(failed or misses) and good_maps and q['wins']>=(3 if stage=='mixed' else 7) and min(fxs.values())>0 and q['mean_saved_ms']>0
    assert passed==result['passed']
    return dict(stage=stage,package=result['package'],receipt=sha(out/'summary.json'),checked_vectors=raw_positions,failed_hashes=len(misses),failed_bounds=len(failed),paired_page_maps=good_maps,pair_count=len(mapindex),timings=controls,passed=passed)
def hashes_structural(maps,depth):
    for v in maps:
        ids=bytes.fromhex(v['page_ids_le']);assert len(ids)==(depth+128)//64*4 and hashlib.sha256(ids).hexdigest()==v['sha256']
        import struct
        a=struct.unpack('<'+'i'*(len(ids)//4),ids);assert len(set(a))==len(a)
    return True
from functools import lru_cache
refs_cache=lru_cache(maxsize=None)(refs)

def packet():
    dirs=sorted(p.parent for p in (ROOT/'results').glob('*/summary.json'))
    assert dirs
    verified={p.name:verify(p) for p in dirs}
    info={'verified_at':utc(),'stages':verified}
    dump(ROOT/'short-checks.json',info)
    lines=['# Step 21 · 4K caller timings','Each 4K trajectory contains 128 continuous teacher-forced decode calls starting at 4,096 occupied tokens on the 40-core M4 Max. Both engines returned all 128,256 vocabulary logits.']
    for name,z in verified.items():
        lines+=['## '+name]
        rs=read(ROOT/'results'/name/'summary.json');rowsout=[]
        for depth,values in rs['timings'].items():
            a=values['tps']
            rowsout.append('| '+depth+' | '+ ' | '.join(f'{a[k]:.2f}' for k in ['stock','candidate','native'])+f" | {values['mean_saved_ms']:+.3f} | {values['wins']}/{values['pairs']} |")
        four=rs['timings']['4096']
        effects=rows(ROOT/'results'/name/'pairs.csv')
        early=[float(v['saved_ms']) for v in effects if v['depth']=='4096' and v['window']=='2-64']
        late=[float(v['saved_ms']) for v in effects if v['depth']=='4096' and v['window']=='65-128']
        band_info=f"At 4K this is {four['mean_saved_ms']*128:+.1f} ms per complete response, with paired savings ranging from {z['timings']['4096']['min_saved_ms']:+.3f} to {z['timings']['4096']['max_saved_ms']:+.3f} ms/token. Calls 2–64 saved {mean(early):+.3f} ms/token and calls 65–128 saved {mean(late):+.3f}. Means by fresh process set were "+' and '.join(f'{v:+.3f}' for v in four['fork_savings'])+' ms/token.'
        lines+=['| Occupied prefix | Stock tok/s | Candidate tok/s | llama.cpp tok/s | ms/token saved | Pairs won |\n|---|---:|---:|---:|---:|---:|\n'+'\n'.join(rowsout),f"The 4K gate {'passed' if z['passed'] else 'missed'}. The verifier rehashed {z['checked_vectors']} full-vocabulary vectors. There were {z['failed_hashes']} frozen-vector mismatches and {z['failed_bounds']} cross-engine agreement failures. Ordered physical prefix and suffix page lists matched across paired routes: {z['paired_page_maps']}.",band_info]
    (ROOT/'findings.md').write_text('\n\n'.join(lines)+'\n')
    names=[p for n in ('common.py','run.py','analyze.py','review.py','seal.py','Short21.java','protocol.md','ready.json','conditional_group.py','conditional-ready.json','short-checks.json','findings.md') if (p:=ROOT/n).exists()]
    names+=list((ROOT/'support').glob('*.py'))+list((ROOT/'fixtures').glob('*'))
    for folder in dirs:
        names.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix in {'.json','.csv'} and not ('attempt-' in str(p) and p.name in ('agreement.csv','hashes.csv','tokens.csv','trajectories.csv','pages.csv','conditions.csv','prefix.csv')))
    packet_name=ROOT/'Step21-4K-model.zip';pairs=sorted(set((p.relative_to(ROOT).as_posix(),p) for p in names))
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        p=Path(d)/packet_name.name;manifest={name:sha(v) for name,v in pairs}
        with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
            for n,v in pairs:z.write(v,n)
            z.writestr('SHA256SUMS',''.join(f'{h}  {k}\n' for k,h in sorted(manifest.items())))
        with zipfile.ZipFile(p) as z:
            assert len(z.namelist())==len(manifest)+1 and z.testzip() is None
            assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
        os.replace(p,packet_name)
    dump(ROOT/'packet.json',dict(path=str(packet_name),sha256=sha(packet_name),bytes=packet_name.stat().st_size,entries=len(pairs)))
    print(json.dumps(verified,indent=2));print((ROOT/'packet.json').read_text())
if __name__=='__main__':packet()
