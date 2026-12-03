"""Exercise gate math with deterministic synthetic clocks before any campaign model timings."""
from run import *
from summarize import analyze
from contextlib import redirect_stdout
import io
for scope in SCOPES:
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);ds=[]
        n=read(F/'fixtures.json')[scope]['steps']
        for fork in [1,2]:
            d=folder/str(fork);d.mkdir();ds.append(d);tr=[];tk=[];hs=[];sc=[]
            for b,order in enumerate(schedule(scope,fork),1):
                for slot,a in enumerate(order,1):
                    ns=[20_000_000-(1_000_000 if a=='exact' and (n==128 or i>=128) else 0) for i in range(n)]
                    tr.append(dict(fork=fork,block=b,slot=slot,arm=a,total_ns=sum(ns),steps=n));tk.extend(dict(fork=fork,block=b,slot=slot,arm=a,call=i+1,wall_ns=v) for i,v in enumerate(ns))
            for pos in range(n+1):
                for a in NAMES.values():hs.append(dict(fork=fork,arm=a,position=pos,step19_sha256='',sha256='same',stock_sha256='same',historical_match=True,replicates=True))
                for a in ['stock','exact']:sc.append(dict(fork=fork,arm=a,position=pos,verdict='PASS',top1_agrees='1',kl_ref_candidate_nats=.001,rms_logits=.01,max_abs_logits=.1,ref_top1_margin=.05,delta_next_nll=0))
            for name,lines in [('trajectories',tr),('tokens',tk),('hashes',hs),('prefix',[dict(fork=fork,a='pass')]),('conditions',[dict(thermal='ok')]),('agreement',sc)]:write(d/(name+'.csv'),lines)
        dst=folder/'summary';dst.mkdir()
        with redirect_stdout(io.StringIO()):analyze(scope,ds,dst)
        s=read(dst/'summary.json');assert s['model_admission'] and s['windows']['response']['wins']==8
        if n==512:assert s['windows']['1-128']['wins']==0 and s['windows']['129-512']['mean_saved_ms']==1.
print('Synthetic baseline, directional wins, input rows, 24K and continuous 32K speed gates passed')
