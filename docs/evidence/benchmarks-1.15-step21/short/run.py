"""Run the registered 4K-only or fresh mixed confirmation on an inherited hardware lock."""
import argparse, hashlib, os, re, subprocess
from contextlib import ExitStack
from pathlib import Path
from common import *
from analyze import check_vectors,summarize

ROUTE={'exact4':1,'group4':4}
def open_arm(stack,folder,depth,cp,fd,is_bench):
    folder.mkdir(); tokens=FIX/f'tokens-{depth}.csv'
    if cp:
        cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',':'.join([str(ROOT/'classes'),*cp]),'Short21',MODEL,tokens,folder,depth]
        if is_bench:cmd.append('bench-route')
    else:cmd=[NATIVE,'context',MODEL,tokens,folder,depth]
    dump(folder/'command.json',list(map(str,cmd)))
    log('open',folder,depth)
    e=Engine(stack,cmd,folder/'engine.log',fd)
    info=(folder/'engine.log').read_text()
    if cp:origins(folder,cp)
    else:assert 'offloaded 33/33 layers to GPU' in info
    times=re.findall(r'(?:public|context)-prefix-ns (\d+)',info);assert len(times)==1
    return e,int(times[0])

def check_package(pkg,stage):
    ready=read(pkg/'ready.json')
    arms=read(pkg/'arms.json')
    pin(read(pkg/'artifacts.json'))
    base=read(BASE/'arms.json')['exact']
    assert len(arms['stock'])==len(arms['exact'])==len(base)==6
    for i,path in enumerate(arms['stock']): assert sha(path)==sha(base[i]),path
    for i,path in enumerate(arms['exact']):
        if i!=3:assert sha(path)==sha(base[i]),path
    assert sha(arms['exact'][3])!=sha(arms['stock'][3])
    return arms

def fresh(stage,fork,pkg,root,arms,fd):
    mixed=stage=='mixed';sp=specs(stage);grid=orders(stage,fork)
    dst=root/f'set-{fork}';dst.mkdir(exist_ok=True)
    opens=(('FACDBE' if mixed else ('CA' if fork==1 else 'AC')))
    frozen=dict(stage=stage,package=str(pkg),package_sha256=sha(pkg/'arms.json'),artifacts_sha256=sha(pkg/'artifacts.json'),source_seal=sha(ROOT/'ready.json'),fork=fork,order=grid,open_order=opens)
    for prior in sorted(dst.glob('attempt-*/complete.json')):
        c=read(prior)
        if c['inputs']==frozen:
            for name,dig in c['ledgers'].items():assert sha(prior.parent/name)==dig
            return prior.parent
    d=dst/f'attempt-{len(list(dst.glob("attempt-*")))+1}';d.mkdir();dump(d/'inputs.json',frozen)
    timing=[];calls=[];ps=[];cond=[];maps=[];folders={};eng={};ids={}
    for depth in {s[1] for s in sp.values()}:
        seq=rows(FIX/f'tokens-{depth}.csv')
        assert [int(r['position']) for r in seq]==list(range(depth+128))
        ids[depth]=[int(r['input_token']) for r in seq]
    def state(label):
        t=subprocess.check_output([THERMAL],text=True).strip()
        cond.append(dict(fork=fork,event=label,time=utc(),thermal=t));write(d/'conditions.csv',cond)
    try:
        with ExitStack() as stack:
            for key in opens:
                role,depth=sp[key];fld=d/key
                cp=None if role=='native' else arms['stock' if mixed and role=='stock' else 'exact']
                engine,n=open_arm(stack,fld,depth,cp,fd,not mixed);eng[key]=engine
                ps.append(dict(fork=fork,arm=key,role=role,depth=depth,slot=len(eng),preparation_ns=n));write(d/'prefix.csv',ps)
                if mixed or role=='native':
                    engine.run('capture')
                    folders[role,depth]=fld if role=='native' else fld/'default'
                else:
                    eng['B']=engine
                    for nr,role_name in ([(0,'stock'),(ROUTE[stage],'candidate')] if fork==1 else [(ROUTE[stage],'candidate'),(0,'stock')]):
                        assert not engine.send(f'route-{nr}')
                        engine.run('capture');folders[role_name,depth]=fld/f'route-{nr}'
            for b,order in enumerate(grid,1):
                state('before-block-'+str(b))
                for slot,key in enumerate(order,1):
                    role,depth=sp[key];e=eng[key]
                    if not mixed and role!='native':
                        nr=0 if role=='stock' else ROUTE[stage]
                        assert not e.send(f'route-{nr}')
                    e.run('warm');t0=utc();total,*ns=e.run('bench');t1=utc()
                    assert len(ns)==128 and .98<=sum(ns)/total<=1
                    timing.append(dict(fork=fork,block=b,slot=slot,arm=key,role=role,depth=depth,start=t0,end=t1,total_ns=total))
                    calls.extend(dict(fork=fork,block=b,arm=key,role=role,depth=depth,call=i+1,visible_keys=depth+i+1,input_token=ids[depth][depth+i],wall_ns=x) for i,x in enumerate(ns))
                    if role!='native':
                        got=e.send('pages');assert len(got)==1
                        ub=bytes.fromhex(got[0]);assert len(ub)==4*((depth+128)//64)
                        maps.append(dict(fork=fork,block=b,arm=key,depth=depth,page_count=len(ub)//4,sha256=hashlib.sha256(ub).hexdigest(),page_ids_le=got[0]));write(d/'pages.csv',maps)
                    write(d/'trajectories.csv',timing);write(d/'tokens.csv',calls)
                state('after-block-'+str(b));log('measured',stage,'fork',fork,'block',b)
        exits={k:e.proc.returncode for k,e in eng.items()};assert all(e==0 for e in exits.values()),exits
        check_vectors(stage,fork,folders,d)
        files=['trajectories.csv','tokens.csv','pages.csv','conditions.csv','prefix.csv','agreement.csv','hashes.csv']
        dump(d/'complete.json',dict(inputs=frozen,process_exits=exits,ledgers={n:sha(d/n) for n in files}))
        return d
    except Exception as e:
        dump(d/'failure.json',dict(utc=utc(),kind=type(e).__name__,message=str(e)));raise

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['exact4','group4','mixed']);p.add_argument('--package',type=Path)
    a=p.parse_args();stage=a.stage
    pkg=a.package if a.package else (PACKAGES/('bench' if stage=='exact4' else 'bench2x2'))
    if stage=='mixed' and not a.package:raise ValueError('A qualified candidate package is required')
    fd=lockfd();pin(read(ROOT/'ready.json')['pins'])
    if stage=='group4':
        first=read(ROOT/'results/exact4/summary.json');assert first['stage']=='exact4' and not first['passed']
    if stage=='mixed':
        primary='group4' if pkg.name in ('two4','twoBoth') else 'exact4';prior=read(ROOT/'results'/primary/'summary.json');assert prior['passed']
    arms=check_package(pkg,stage)
    key=stage+'-'+pkg.name if stage=='mixed' else stage
    out=ROOT/'results'/key;out.mkdir(parents=True,exist_ok=True)
    attempts=[fresh(stage,f,pkg,out,arms,fd) for f in ([1] if stage=='mixed' else [1,2])]
    summarize(stage,pkg,attempts,out)
if __name__=='__main__':main()
