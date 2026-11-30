"""Fresh four-pair confirmation with normal separately packaged runtimes and full matched KV maps."""
import argparse
from collections import defaultdict
from statistics import mean
from common import *
def confirm(scope,pkg):
    assert scope in SCOPES;fd=lockfd();seal=checkseal()
    decisions={s:read(ROOT/'results'/s/'summary.json') for s in SCOPES}
    if not all(v['model_admission'] for v in decisions.values()):raise RuntimeError('Long primary gates did not both pass.')
    cp=package(pkg)
    if sha(cp['exact'][3])==read(ROOT/'ready.json')['bench_jar']:raise ValueError('Clean package required')
    details=dict(scope=scope,seal=seal,package=str(pkg),primitives_sha256=sha(cp['exact'][3]),stock_sha256=sha(cp['stock'][3]),
                 package_arms_sha256=sha(pkg/'arms.json'),initial_decisions={s:sha(ROOT/'results'/s/'summary.json') for s in SCOPES})
    base=ROOT/'confirmations'/scope
    kept=reusable(base,details)
    if kept:
        save(base/'summary.json',read(kept/'summary.json'));return
    d=new_attempt(base);save(d/'inputs.json',details)
    hashes=[];timing=[];tokens=[];states=[];order=['AB','BA','BA','AB']
    if scope=='independent32':order=[v[::-1] for v in order]
    def ticket(b,arm):return f'confirm{b}{arm}'
    try:
        with ExitStack() as stack:
            engines={}
            for arm in (['A','B'] if scope=='independent32' else ['B','A']):
                pkg_arm='stock' if arm=='A' else 'exact';folder=d/arm
                keys={ticket(b,arm):-1 for b in range(5)}
                note(scope,'fresh clean package loading',pkg_arm)
                e=engine(stack,folder,scope,cp[pkg_arm],keys,fd);engines[arm]=e
                hashes+=capture(folder,e,ticket(0,arm),scope,pkg_arm)
                write(d/'hashes.csv',hashes)
            for block,ab in enumerate(order,1):
                states.append(dict(block=block,thermal=state(),utc=now()))
                for slot,arm in enumerate(ab,1):
                    t=ticket(block,arm);run_response(engines[arm],'warm',t)
                    start=now();total,ns=run_response(engines[arm],'bench',t);end=now()
                    timing.append(dict(block=block,slot=slot,arm=arm,start=start,end=end,total_ns=total,**ms_windows(total,ns)))
                    tokens.extend(dict(block=block,slot=slot,arm=arm,call=j+1,visible_keys=DEPTH+j+1,wall_ns=v) for j,v in enumerate(ns))
                write(d/'timing.csv',timing);write(d/'tokens.csv',tokens);write(d/'conditions.csv',states);note(scope,'fresh package pair',block)
        assert all(e.proc.returncode==0 for e in engines.values())
        page={a:maps(d/a) for a in 'AB'}
        mapped=all(v['matched'] for v in page.values()) and page['A']['end_hashes']==page['B']['end_hashes'] and page['A']['prefix_hash']==page['B']['prefix_hash']
        pairs=[];windows={}
        for win in WINDOWS:
            for b,g in enumerate(order,1):
                a,c=[next(t[win] for t in timing if t['arm']==side and t['block']==b) for side in 'AB']
                pairs.append(dict(window=win,block=b,order=g,stock_ms=a,exact_ms=c,saved_ms=a-c))
            p=[v for v in pairs if v['window']==win]
            windows[win]=dict(wins=sum(x['saved_ms']>0 for x in p),saved_ms=mean(x['saved_ms'] for x in p),stock_ms=mean(x['stock_ms'] for x in p),exact_ms=mean(x['exact_ms'] for x in p))
        write(d/'pairs.csv',pairs)
        bits=all(x['identical'] for x in hashes);w=windows['129-512'];speed=w['wins']>=3 and w['saved_ms']>0 and min(windows[k]['saved_ms'] for k in ('129-256','257-384','385-512'))>0
        summ=dict(inputs=details,attempt=str(d),windows=windows,identical=sum(x['identical'] for x in hashes),vectors=len(hashes),page_maps=page,page_match=mapped,numerical_pass=bits,performance_pass=speed,accepted=mapped and bits and speed,ledgers={p.name:sha(p) for p in d.glob('*.csv')})
        save(d/'summary.json',summ);save(base/'summary.json',summ)
        extra=[d/'summary.json',*d.glob('*.csv'),*(f for a in 'AB' for f in (d/a).glob('*.csv')),*(d/a/'prefix-pages.txt' for a in 'AB')]
        save(d/'complete.json',dict(inputs=details,ledgers={p.relative_to(d).as_posix():sha(p) for p in extra}))
        note(scope,'fresh confirmation',summ['accepted'],w)
    except Exception as ex:save(d/'failure.json',dict(when=now(),error=repr(ex)));raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('scope',choices=SCOPES);ap.add_argument('--package',type=Path,required=True)
    ns=ap.parse_args();confirm(ns.scope,ns.package.resolve())
