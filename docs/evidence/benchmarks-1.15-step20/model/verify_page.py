"""Independently recalculate an optional positive-screen model trial from its raw logits and per-call clocks."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from run import R,OUT,SCOPES,rows,read,sha,dump
def verify(scope):
    d=R/'page-confirmations'/scope;s=read(d/'summary.json');p=Path(s['attempt'])
    for f,h in s['ledgers'].items():assert sha(p/f)==h
    spectrum=rows(p/'hashes.csv')
    assert all(sha(p/v['arm']/f"logits-{v['position']}.f32")==v['sha256'] for v in spectrum)
    ok=sum(v['sha256']==v['prior_exact_sha256']==v['prior_stock_sha256'] for v in spectrum)
    assert s['identical']==ok and s['vectors']==len(spectrum)
    t=rows(p/'trajectories.csv');ts=rows(p/'tokens.csv')
    assert len(t)==8 and len(ts)==8*int(t[0]['steps'])
    dts=defaultdict(list)
    for x in ts:dts[int(x['block']),x['arm']].append(int(x['wall_ns']))
    days={}
    for x in t:
        b=int(x['block']);a=x['arm'];n=int(x['steps']);ns=dts[b,a]
        assert len(ns)==n and 0.98<=sum(ns)/int(x['total_ns'])<=1
        days[b,a,'response']=int(x['total_ns'])/(1e6*n)
        for start in range(0,n,128):days[b,a,f'{start+1}-{start+128}']=mean(ns[start:start+128])/1e6
        if n>128:days[b,a,'129-512']=mean(ns[128:])/1e6
    for win,info in s['windows'].items():
        delta=[days[b,'stock',win]-days[b,'exact',win] for b in range(1,5)]
        assert abs(info['saved_ms']-mean(delta))<=1e-12 and info['wins']==sum(v>0 for v in delta)
    target=s['windows']['response']
    speed=target['wins']>=3 and target['saved_ms']>0 and all(v['saved_ms']>0 for w,v in s['windows'].items() if w not in {'response','129-512'})
    assert speed==s['timing_pass'] and s['accepted']==(speed and ok==len(spectrum))
    receipt=dict(scope=scope,verified_vectors=ok,total_vectors=len(spectrum),wins=target['wins'],mean_ms_saved=target['saved_ms'],accepted=s['accepted'])
    dump(d/'verification.json',receipt);print(receipt)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scope',choices=SCOPES);verify(parser.parse_args().scope)
