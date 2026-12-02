from collections import defaultdict
from pathlib import Path
from statistics import mean,median
from common import ROOT,FIX,read,rows,write,dump,sha,orders,specs,log,logits,metrics,refs,VOCAB

def check_vectors(stage,fork,folders,d):
    h=[];scores=[]
    for depth in sorted(set(v[1] for v in specs(stage).values())):
        ref=refs(depth)
        for pos in range(depth-1,depth+128):
            vals={a:logits(folders[a,depth]/f'logits-{pos}.f32') for a in ('stock','candidate','native')}
            cache={}
            for a,(vec,dig) in vals.items():
                frozen=ref['native' if a=='native' else 'stock',pos]
                h.append(dict(fork=fork,depth=depth,role=a,position=pos,sha256=dig,stock_sha256=vals['stock'][1],frozen_sha256=frozen,identical=dig==frozen))
                if a!='native':
                    if dig not in cache:cache[dig]=metrics(vals['native'][0],vec)
                    scores.append(dict(fork=fork,depth=depth,role=a,position=pos,**cache[dig]))
    write(d/'hashes.csv',h);write(d/'agreement.csv',scores)

def summarize(stage,pkg,attempts,dst):
    merged={name:[row for d in attempts for row in rows(d/(name+'.csv'))] for name in ('trajectories','tokens','hashes','agreement','pages','prefix','conditions')}
    for name,rr in merged.items():write(dst/(name+'.csv'),rr)
    grouped=defaultdict(list)
    for r in merged['tokens']:grouped[int(r['fork']),int(r['block']),r['arm']].append(r)
    page={(int(r['fork']),int(r['block']),r['arm']):r['page_ids_le'] for r in merged['pages']}
    tr=merged['trajectories'];v={};sp=specs(stage)
    for r in tr:
        f,b,k,slot= int(r['fork']),int(r['block']),r['arm'],int(r['slot'])
        assert k==orders(stage,f)[b-1][slot-1] and (f,b,k) not in v
        ts=grouped[f,b,k];ns=[int(t['wall_ns']) for t in ts]
        assert len(ns)==128 and [int(t['call']) for t in ts]==list(range(1,129))
        total=int(r['total_ns'])
        assert .98<=sum(ns)/total<=1
        v[f,b,k]={band:val for band,val in [('response',total/128e6),('first',ns[0]/1e6),('2-64',mean(ns[1:64])/1e6),('65-128',mean(ns[64:])/1e6)]}
    sets=1 if stage=='mixed' else 2
    assert len(v)==4*sets*len(sp)
    checks={};pairs=[]
    for dep in sorted(set(s[1] for s in sp.values())):
        arms={r:k for k,(r,z) in sp.items() if z==dep}
        for band in ['response','first','2-64','65-128']:
            for f in range(1,sets+1):
                for b in range(1,5):
                    a,x,n=[v[f,b,arms[role]][band] for role in ('stock','candidate','native')]
                    matches=page[f,b,arms['stock']]==page[f,b,arms['candidate']]
                    pairs.append(dict(depth=dep,window=band,fork=f,block=b,stock_ms=a,candidate_ms=x,native_ms=n,saved_ms=a-x,exact_page_map=matches))
        rr=[p for p in pairs if p['depth']==dep and p['window']=='response']
        means=[mean(p['saved_ms'] for p in rr if p['fork']==f) for f in range(1,sets+1)]
        wins=sum(p['saved_ms']>0 for p in rr)
        av={key:mean(p[key+'_ms'] for p in rr) for key in ('stock','candidate','native')}
        gate=(wins>=(3 if stage=='mixed' else 7)) and min(means)>0 and mean(means)>0
        checks[str(dep)]=dict(pairs=len(rr),wins=wins,ms=av,tps={k:1000/x for k,x in av.items()},native_share=av['native']/av['candidate'],ms_to_90=av['candidate']-av['native']/.9,
            mean_saved_ms=mean(p['saved_ms'] for p in rr),median_saved_ms=median(p['saved_ms'] for p in rr),fork_savings=means,page_maps_equal=all(p['exact_page_map'] for p in rr),timing_pass=gate)
    assert len(merged['hashes'])==sets*129*len(sp)
    fh=[v for v in merged['hashes'] if v['identical']!='True'];fa=[v for v in merged['agreement'] if v['verdict']!='PASS']
    verified=not fh and not fa; maps=all(v['page_maps_equal'] for v in checks.values())
    write(dst/'pairs.csv',pairs)
    result=dict(stage=stage,package=str(pkg),attempts=[str(d) for d in attempts],timings=checks,fail_hashes=fh,fail_agreement=fa,
                checked=len(merged['hashes']),agreement_count=len(merged['agreement']),numeric_pass=verified,maps_pass=maps,
                passed=bool(verified and maps and checks['4096']['timing_pass']),ledgers={p.name:sha(p) for p in dst.glob('*.csv')})
    dump(dst/'summary.json',result);log('result',stage,checks,'accepted',result['passed'])
