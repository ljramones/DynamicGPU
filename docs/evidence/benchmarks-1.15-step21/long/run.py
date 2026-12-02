"""Run blinded paired 512-call comparisons in two independent, single-resident JVMs."""
import sys
from common import *
def process(scope,fork,cp,seal):
    details=dict(scope=scope,fork=fork,seal=seal,schedule=sha(ROOT/'schedule.json'),package=sha(KERNEL/'arms.json'),package_inputs=sha(KERNEL/'artifacts.json'))
    base=ROOT/'results'/scope/f'set-{fork}'
    done=reusable(base,details)
    if done:return done
    d=new_attempt(base);save(d/'inputs.json',details)
    schedule=read(ROOT/'schedule.json')[scope][str(fork)]
    capture_order=['cstock','cexact'] if (scope=='legacy32')==(fork==1) else ['cexact','cstock']
    keys={'cstock':0,'cexact':2,**{s['ticket']:s['mode'] for s in schedule}}
    timing=[];tokens=[];hashes=[];conditions=[];folder=d/'jvm'
    try:
        with ExitStack() as stack:
            note(scope,'set',fork,'opening one graph')
            e=engine(stack,folder,scope,cp,keys,lockfd())
            for t in capture_order:hashes+=capture(folder,e,t,scope,'stock' if t=='cstock' else 'exact')
            write(d/'hashes.csv',hashes)
            for i,s in enumerate(schedule):
                ticket=s['ticket'];b=s['block']
                if i%4==0:conditions.append(dict(block=b,when=now(),thermal=state()))
                run_response(e,'warm',ticket)
                start=now();total,ns=run_response(e,'bench',ticket);end=now()
                timing.append(dict(fork=fork,block=b,pair_slot=s['pair_slot'],slot=s['slot'],ticket=ticket,start=start,end=end,total_ns=total))
                tokens.extend(dict(fork=fork,block=b,ticket=ticket,call=j+1,visible_keys=DEPTH+j+1,wall_ns=v) for j,v in enumerate(ns))
                write(d/'timing.csv',timing);write(d/'tokens.csv',tokens);write(d/'conditions.csv',conditions)
                if i%4==3:note(scope,'set',fork,'blinded block',b,'complete')
        assert e.proc.returncode==0
        mapping=maps(folder);save(d/'map-check.json',mapping)
        paths=[*d.glob('*.csv'),d/'map-check.json',folder/'maps.csv',folder/'capture-append.csv',folder/'prefix-pages.txt',folder/'origins.csv',folder/'command.json',folder/'key.csv']
        result=dict(inputs=details,completed=now(),ledgers={p.relative_to(d).as_posix():sha(p) for p in paths},exit=e.proc.returncode)
        save(d/'complete.json',result)
        return d
    except Exception as e:save(d/'failure.json',dict(when=now(),error=repr(e)));raise
def main(scope):
    assert scope in SCOPES;lockfd()
    seal=checkseal();cp=package(KERNEL)['exact']
    assert sha(cp[3])==read(ROOT/'ready.json')['bench_jar']
    attempts=[process(scope,f,cp,seal) for f in (1,2)]
    from analysis import analyze
    result=analyze(scope,attempts)
    note(scope,'decision',result['model_admission'],result['windows']['129-512'])
if __name__=='__main__':main(sys.argv[1])
