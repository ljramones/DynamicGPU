"""One pinned, retrospective, serial real-model phase under the outer benchmark lock."""
import argparse
from contextlib import ExitStack
import itertools
import platform
import re
from statistics import mean
import subprocess
from common import *
sys.path.insert(0,str(R/'support'))
from step13_reference import Engine
from score import logits,metrics

def env(cmd):
    return subprocess.check_output(cmd,text=True,stderr=subprocess.STDOUT).strip()

def open_arm(stack,d,role,info,scope,fd):
    depth,steps=CASES[scope];p=d/role;p.mkdir()
    args=[MODEL,FIX/(scope+'.csv'),p,depth,steps]
    base=['java','--enable-native-access=ALL-UNNAMED','-Xmx8g']
    if role=='step10':
        command=base+['-Dnnjava.step10.allowFp16Reconstruction=true','-cp',':'.join([str(R/'classes10'),*info['cp10']]),'org.dynamisengine.nn.step10.Legacy22',*args]
    elif role=='step21':
        command=base+['-cp',':'.join([str(R/'classes21'),*info['cp21']]),'Resident20',*args]
    else:
        command=[NATIVE,'context',*args]
    save(p/'command.json',list(map(str,command)))
    e=Engine(stack,command,p/'engine.log',fd)
    content=(p/'engine.log').read_text()
    if role=='native':
        if 'offloaded 33/33 layers to GPU' not in content:raise ValueError('Native offload')
    else:
        origins=items(p/'origins.csv')
        actual={Path(v.get('jar',v.get('location'))).resolve() for v in origins}
        expected=set(map(lambda x:Path(x).resolve(),info['cp10' if role=='step10' else 'cp21']))
        if role=='step10':expected.add(R/'classes10')
        if actual!=expected:raise ValueError(str(actual^expected))
    prefix=re.findall(r'(?:legacy|public|context)-prefix-ns (\d+)',content)
    if len(prefix)!=1:raise ValueError('Missing prefix time: '+str(p))
    return e,int(prefix[0])

def run_response(e,cmd,steps):
    t,*ns=map(int,e.send(cmd))
    if len(ns)!=steps or min(ns)<=0 or sum(ns)>t or (cmd=='bench' and sum(ns)<.98*t):raise ValueError('Timing inventory for '+cmd)
    return t,ns

def check(d,scope,active):
    depth,steps=CASES[scope];prior=items(FIX/(scope+'-hashes.csv'))
    hashes=[];scored=[]
    for arm in active:
        for r in prior:
            p=int(r['position'])
            h=sha(d/arm/f'logits-{p}.f32')
            hashes.append(dict(arm=arm,position=p,sha256=h,prior=r[arm],frozen_match=('' if not r[arm] else int(h==r[arm]))))
    write(d/'hashes.csv',hashes)
    if 'native' in active:
        for arm in active:
            if arm=='native':continue
            file=d/f'{arm}-agreement.csv'
            subprocess.run([R/'score',d,str(depth-1),str(depth+steps-1),'native',arm,file],check=True)
            rr=items(file);assert len(rr)==steps+1
            for j in [0,steps//2,steps]:
                p=depth-1+j
                rr0=metrics(logits(d/'native'/f'logits-{p}.f32')[0],logits(d/arm/f'logits-{p}.f32')[0])
                assert rr[j]['verdict']==rr0['verdict']
                if rr[j]['finite']=='1':
                    assert abs(float(rr[j]['kl_nats'])-rr0['kl_ref_candidate_nats'])<1e-9 and abs(float(rr[j]['rms'])-rr0['rms_logits'])<1e-9
            scored+=rr
    return dict(frozen_checked=sum(r['frozen_match']!='' for r in hashes),frozen_failed=sum(r['frozen_match']==0 for r in hashes),
                failed_frozen_positions=[(r['arm'],r['position']) for r in hashes if r['frozen_match']==0],
                checks={a:dict(compared=sum(r['arm']==a for r in scored),pass_count=sum(r['arm']==a and r['verdict']=='PASS' for r in scored),max_kl=max((float(r['kl_nats']) for r in scored if r['arm']==a and r['finite']=='1'),default=None),
                top1_equal=sum(r['arm']==a and r['native_top1']==r['candidate_top1'] for r in scored)) for a in active if a!='native'})

def summarize(trajectories,tokens,depth,steps):
    def sub(records,scale=1):
        keys=sorted({r['arm'] for r in records});x={}
        for arm in keys:
            rows=[r for r in records if r['arm']==arm]
            x[arm]=dict(ms_token=mean(r['ns']/scale/1e6 for r in rows),tok_s=1e9*scale/mean(r['ns'] for r in rows))
        for arm in keys:
            if 'native' in keys:x[arm]['native_share']=x[arm]['tok_s']/x['native']['tok_s']
        pairs={}
        for a,b in itertools.combinations(['step10','step21','native'],2):
            if a not in x or b not in x:continue
            d=[(next(r for r in records if r['arm']==a and r['block']==n)['ns']-next(r for r in records if r['arm']==b and r['block']==n)['ns'])/(scale*1e6) for n in range(1,7)]
            pairs[a+'-minus-'+b]=dict(ms_saved_per_token=mean(d),pair_savings_ms_token=d,faster_after=sum(v>0 for v in d))
        return dict(arms=x,contrasts=pairs)
    windows={}
    for lo in range(1,steps+1,128):
        rec=[]
        for arm,block in sorted(set((i['arm'],i['block']) for i in tokens)):
            ns=sum(j['wall_ns'] for j in tokens if j['arm']==arm and j['block']==block and lo<=j['call']<lo+128)
            rec.append(dict(arm=arm,block=block,ns=ns))
        windows[f'{lo}-{lo+127}']=sub(rec,128)
    return dict(response=sub([dict(arm=r['arm'],block=r['block'],ns=r['total_ns']) for r in trajectories],steps),windows=windows)

def main(scope):
    fd=lockfd();seal=pins()
    if [MODEL.stat().st_size,MODEL.stat().st_mtime_ns]!=seal['model_stat'] or sha(MODEL)!=seal['model_sha256']:raise RuntimeError('Checkpoint changed')
    depth,steps=CASES[scope];info=read(R/'origins.json');results=R/'results'/scope;results.mkdir(parents=True,exist_ok=True)
    batch=sha(R/'ready.json');dates=items(FIX/(scope+'.csv'));prior=results/'summary.json'
    if prior.exists():
        c=read(prior)
        if c['seal']==batch and all(sha(Path(c['attempt'])/f)==h for f,h in c['ledgers'].items()):log(scope,'verified previous completion');return
    d=results/f'attempt-{1+len(list(results.glob("attempt-*")))}';d.mkdir()
    save(d/'inputs.json',dict(seal=batch,start=now(),open_order=OPENS[scope],schedule=ORDERS[scope],depth=depth,steps=steps,
        power=env(['pmset','-g','custom']),supply=env(['pmset','-g','batt']),os=platform.platform(),java=env(['java','-version'])))
    tracks=[];tokens=[];prefix=[];states=[];arms={};errs=[]
    try:
        with ExitStack() as outer:
            for key in OPENS[scope]:
                role=ROLES[key];log(scope,'opening',role)
                local=ExitStack()
                try:
                    t0=now();e,ns=open_arm(local,d,role,info,scope,fd)
                    prefix.append(dict(arm=role,start=t0,end=now(),prefix_ns=ns));write(d/'prefix.csv',prefix)
                    run_response(e,'capture',steps)
                    outer.enter_context(local);arms[key]=e
                except Exception as error:
                    local.close()
                    errs.append(dict(arm=role,error=repr(error)));save(d/'arm-error.json',errs)
                    if role!='step10':raise
            if not {'B','C'}<=set(arms):raise RuntimeError('Need recent and native')
            for block,order in enumerate(ORDERS[scope],1):
                for slot,key in enumerate(order,1):
                    if key not in arms:continue
                    arm=ROLES[key];e=arms[key]
                    states.append(dict(block=block,slot=slot,arm=arm,time=now(),thermal=env([THERMAL])));write(d/'conditions.csv',states)
                    run_response(e,'warm',steps);start=now();total,ns=run_response(e,'bench',steps);end=now()
                    tracks.append(dict(block=block,slot=slot,arm=arm,start=start,end=end,total_ns=total,steps=steps));write(d/'trajectories.csv',tracks)
                    tokens.extend(dict(block=block,arm=arm,slot=slot,call=i+1,position=depth+i,input_id=dates[depth+i]['input_token'],wall_ns=t) for i,t in enumerate(ns))
                    write(d/'tokens.csv',tokens)
                log(scope,'block',block,order)
        assert all(e.proc.returncode==0 for e in arms.values())
        scores=check(d,scope,[ROLES[k] for k in arms]);time=summarize(tracks,tokens,depth,steps)
        ledgers={p.name:sha(p) for p in sorted(d.glob('*.csv'))}
        status=dict(complete=True,seal=batch,scope=scope,utc=now(),attempt=str(d),errors=errs,process_exits={ROLES[k]:v.proc.returncode for k,v in arms.items()},scores=scores,timing=time,ledgers=ledgers)
        save(d/'summary.json',status);save(prior,status);log(scope,'complete',scores)
    except BaseException as ex:
        save(d/'failure.json',dict(utc=now(),error=repr(ex)));raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scope',choices=CASES);main(p.parse_args().scope)
