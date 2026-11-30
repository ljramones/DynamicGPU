from collections import Counter
from contextlib import ExitStack
from statistics import mean
import re
from common import *
out=ROOT/'results/schedule'
MIX=('ABDC','BCAD','CDBA','DACB')
PERIODS=[(1,'only'),(1,'mixed'),(2,'mixed'),(2,'only')]
def order(fork,mode):
    grid=MIX if fork==1 else tuple(x[::-1] for x in reversed(MIX))
    return [x if mode=='mixed' else ''.join(a for a in x if a in 'AB') for x in grid]
def run(n):
    fd=lockfd(); seal=read(ROOT/'schedule-pins.json');pin(seal)
    for index,(s,mode) in enumerate(PERIODS,1):
        base=out/f'p{index}';base.mkdir(parents=True,exist_ok=True)
        if (base/'complete.json').exists():
            prior=read(base/'complete.json');pin(prior['outputs'])
            assert prior['seal']==sha(ROOT/'schedule-pins.json')
            continue
        d=base/f'attempt-{len(list(base.glob("attempt-*")))+1}';d.mkdir()
        grid=order(s,mode);openorder=('BDAC' if s==1 else 'CADB') if mode=='mixed' else ('BA' if s==1 else 'AB')
        dump(d/'inputs.json',dict(period=index,fork=s,mode=mode,orders=grid,open_order=openorder,sha=sha(ROOT/'schedule-pins.json')))
        tr=[];calls=[];hashes=[];prefix=[];conditions=[]
        def cond(event):
            conditions.append(dict(time=utc(),event=event,thermal=command('/private/tmp/step13-20261128/context/build/thermal'),power=command('pmset','-g','batt'),swap=command('sysctl','-n','vm.swapusage')))
            write(d/'conditions.csv',conditions)
        engines={}
        with ExitStack() as stack:
            for key in openorder:
                engine,depth=SPECS[key];folder=d/key;folder.mkdir();log('open',index,key,depth)
                ids=FIX/f'tokens-{depth}.csv'
                cmd=[NATIVE,'context',MODEL,ids,folder,depth] if engine=='llama' else ['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',':'.join([str(ROOT/'classes'),*CP]),'Resident19',MODEL,ids,folder,depth]
                e=engines[key]=Engine(stack,cmd,folder/'engine.log',fd)
                info=(folder/'engine.log').read_text()
                if engine=='llama':
                    if 'offloaded 33/33 layers to GPU' not in info:raise RuntimeError('Incomplete native offload')
                else:origins(folder)
                times=re.findall(r'(?:public|context)-prefix-ns (\d+)',info);assert len(times)==1
                prefix.append(dict(engine=engine,depth=depth,prep_ns=int(times[0]),slot=len(engines)));write(d/'prefix.csv',prefix)
                e.run('capture');hashes+=capture(folder,engine,depth);write(d/'hashes.csv',hashes)
            for block,perm in enumerate(grid,1):
                cond(f'before-{block}')
                for slot,key in enumerate(perm,1):
                    eng,depth=SPECS[key]; engines[key].run('warm');start=utc();total,*ns=engines[key].run('bench')
                    assert len(ns)==128 and 0.98<=sum(ns)/total<=1
                    tr.append(dict(fork=s,mode=mode,period=index,block=block,slot=slot,arm=key,engine=eng,depth=depth,start=start,end=utc(),total_ns=total,ms_token=total/128e6,first_ms=ns[0]/1e6,early_ms=mean(ns[1:64])/1e6,late_ms=mean(ns[64:])/1e6))
                    calls.extend(dict(period=index,block=block,arm=key,offset=i,position=depth+i,wall_ns=x) for i,x in enumerate(ns))
                    write(d/'trajectories.csv',tr);write(d/'tokens.csv',calls)
                cond(f'after-{block}');log('completed',index,block,perm)
        assert all(e.proc.returncode==0 for e in engines.values())
        assert len(tr)==len(openorder)*4 and len(hashes)==129*len(openorder)
        dump(base/'complete.json',dict(attempt=str(d),seal=sha(ROOT/'schedule-pins.json'),outputs={str(p):sha(p) for p in d.glob('*.csv')},exits={k:e.proc.returncode for k,e in engines.items()}))
    summarize()
def summarize():
    tr=[];calls=[];hashes=[];prefix=[];conditions=[]
    for index,(s,mode) in enumerate(PERIODS,1):
        receipt=read(out/f'p{index}/complete.json');pin(receipt['outputs'])
        d=Path(receipt['attempt'])
        tr+=rows(d/'trajectories.csv');calls+=rows(d/'tokens.csv')
        hashes+=[dict(period=index,**r) for r in rows(d/'hashes.csv')]
        prefix+=[dict(period=index,**r) for r in rows(d/'prefix.csv')]
        conditions+=[dict(period=index,**r) for r in rows(d/'conditions.csv')]
    expected={(s,mode,b,k) for s,mode in PERIODS for b in range(1,5) for k in order(s,mode)[b-1]}
    ix={(int(r['fork']),r['mode'],int(r['block']),r['arm']):r for r in tr}
    assert set(ix)==expected and len(ix)==len(tr)==48 and len(calls)==6144 and len(hashes)==1548
    for z in (1,2):
        for b in range(1,5):assert order(z,'only')[b-1]==''.join(k for k in order(z,'mixed')[b-1] if k in 'AB')
    totals=[]
    for z in (0,1,2):
        for mode in ('only','mixed'):
            for a in ('AB' if mode=='only' else 'ABCD'):
                rs=[r for r in tr if r['mode']==mode and r['arm']==a and (not z or int(r['fork'])==z)]
                t=mean(int(r['total_ns']) for r in rs)/128e6
                totals.append(dict(fork=z,mode=mode,arm=a,engine=SPECS[a][0],depth=SPECS[a][1],blocks=len(rs),ms_token=t,tok_s=1000/t))
    contrasts=[]
    for s in (1,2):
        for b in range(1,5):
            p={(k,mode):float(ix[s,mode,b,k]['ms_token']) for k in 'AB' for mode in ('mixed','only')}
            d={k:p[k,'mixed']-p[k,'only'] for k in 'AB'}
            contrasts.append(dict(fork=s,block=b,nnjava_mixed_minus_only_ms=d['A'],llama_mixed_minus_only_ms=d['B'],gap_shift_ms=d['A']-d['B']))
    for filename,rs in [('trajectories',tr),('tokens',calls),('hashes',hashes),('prefix',prefix),('conditions',conditions),('totals',totals),('contrasts',contrasts)]:write(out/(filename+'.csv'),rs)
    dump(out/'summary.json',dict(accepted=True,hashes=len(hashes),tokens=len(calls),trials=len(tr),arms=totals,contrasts={k:[mean(x[k] for x in contrasts if x['fork']==s) for s in (1,2)] for k in contrasts[0] if k not in ('fork','block')}))
if __name__=='__main__':
    if sys.argv[1:] == ['--summarize']:summarize()
    else:run(None)
