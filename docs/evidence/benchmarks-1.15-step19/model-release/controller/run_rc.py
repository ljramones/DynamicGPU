"""Run the separate release-candidate confirmation under the hardware lock after V2 exact qualifies."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
from contextlib import ExitStack
from statistics import mean
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from model import ROOT,STAGES,MODEL,Engine,now,note,read,rows,write,sha,dump,provenance,tally,verified_origins

RC=Path('/private/tmp/step19-kernels/rc')
OUT=ROOT/'rc-results'
STUDIES=('legacy32','independent32','control4')
SCHEDULE={'legacy32':('AB','BA','BA','AB'),'independent32':('BA','AB','AB','BA'),'control4':()}
NAMES={'A':'stock','B':'exact'}
def pins():
    for p,d in read(HERE/'frozen.json').items():
        if sha(p)!=d:raise ValueError('Changed frozen RC input '+p)

def run(scope):
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    if not os.path.samestat(os.fstat(fd),lock.stat()):raise RuntimeError('Missing shared hardware lock')
    pins()
    v2=read(ROOT/'decisions.json')['model_gates']['exact']
    if not v2['all_model_gates']:raise RuntimeError('V2 exact did not earn RC confirmation')
    v2prov,ids=provenance(scope)
    prev=ROOT/'results'/scope
    v2table=rows(prev/'hashes.csv')
    expected={(r['arm'],int(r['position'])):r['sha256'] for r in v2table if r['fork']=='1' and r['arm'] in ('stock','exact')}
    depth=STAGES[scope]
    for pos in range(depth-1,depth+128):assert expected['stock',pos]==expected['exact',pos]
    cp=read(RC/'arms.json');artifacts=read(RC/'artifacts.json')
    for arm,paths in cp.items():
        assert len(paths)==6 and all(sha(p)==artifacts[p] for p in paths)
        for i,p in enumerate(paths):
            if i!=3 or arm=='stock':assert sha(p)==sha(v2prov['arms']['stock'][i])
    p=OUT/scope;p.mkdir(parents=True,exist_ok=True)
    conf=dict(stage=scope,depth=depth,root_revision=read(RC/'provenance.json')['sources']['exact']['revision'],common_lock=str(lock),
        sealed_input_sha256=sha(HERE/'frozen.json'),v2_frozen_accuracy_ledger=sha(prev/'hashes.csv'),initial_v2_decision=sha(ROOT/'decisions.json'),
        package_shas={arm:[sha(f) for f in paths] for arm,paths in cp.items()},token_sha256=sha(v2prov['tokens']),schedule=list(SCHEDULE[scope]))
    if (p/'summary.json').exists():
        old=read(p/'summary.json')
        if old['provenance']!=conf:raise ValueError('Completed RC run has changed provenance')
        for f,d in old['ledger_sha256'].items():assert sha(Path(old['attempt'])/f)==d
        note('RC already complete',scope);return
    d=p/f'attempt-{len(list(p.glob("attempt-*")))+1}';d.mkdir()
    dump(d/'inputs.json',conf);tr=[];ts=[];hashes=[];pairs=[];prefix=[];routes=[]
    try:
        with ExitStack() as stack:
            engines={}
            for arm in (('exact','stock') if scope=='independent32' else ('stock','exact')):
                folder=d/arm;folder.mkdir();note('RC',scope,'load',arm)
                e=Engine(stack,['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',':'.join([str(HERE/'classes'),*cp[arm]]),
                    'RCResident',MODEL,v2prov['tokens'],folder,depth,arm],folder/'engine.log',fd)
                engines[arm]=e;verified_origins(folder,cp[arm]);e.run('capture')
                observed=rows(folder/'route-check.csv');assert [int(r['position']) for r in observed]==list(range(depth-1,depth+128))
                for r in observed:
                    pos=int(r['position']); active=r['exact_pipeline_available']=='true'
                    expected_active=arm=='exact' and depth==32768 and pos>=depth
                    routes.append(dict(arm=arm,position=pos,available=active,eligible=expected_active,pass_route=active==expected_active))
                    f=folder/f'logits-{pos}.f32';assert f.stat().st_size==4*128256
                    digest=sha(f)
                    hashes.append(dict(arm=arm,position=pos,sha256=digest,v2_stock_sha256=expected['stock',pos],v2_exact_sha256=expected['exact',pos],
                        matches_v2_stock=digest==expected['stock',pos],matches_v2_exact=digest==expected['exact',pos]))
                prefix.append(dict(arm=arm,prefix_ns=next(int(line.rsplit(' ',1)[-1]) for line in (folder/'engine.log').read_text().splitlines() if line.startswith('public-prefix-ns '))))
                write(d/'hashes.csv',hashes);write(d/'routes.csv',routes);write(d/'prefix.csv',prefix)
            for block,pair in enumerate(SCHEDULE[scope],1):
                for slot,char in enumerate(pair,1):
                    arm=NAMES[char];e=engines[arm]
                    e.run('warm');before=now();total,*ns=e.run('bench')
                    tr.append(tally(before,1,block,slot,NAMES[pair[slot-2]] if slot>1 else '',arm,total,ns))
                    ts.extend(dict(block=block,slot=slot,arm=arm,position=depth+j,wall_ns=t) for j,t in enumerate(ns))
                group=tr[-2:];by={r['arm']:r['total_ns'] for r in group}
                pairs.append(dict(block=block,order=pair,saved_ms_token=(by['stock']-by['exact'])/128e6,ratio=by['exact']/by['stock']))
                write(d/'trajectories.csv',tr);write(d/'tokens.csv',ts);write(d/'pairs.csv',pairs)
                note('RC',scope,pairs[-1])
        exits={arm:e.proc.returncode for arm,e in engines.items()}
        if any(exits.values()):raise RuntimeError('Nonzero model close '+str(exits))
        wins=sum(v['saved_ms_token']>0 for v in pairs);saving=mean(v['saved_ms_token'] for v in pairs) if pairs else None
        numerical=all(h['matches_v2_stock'] and h['matches_v2_exact'] for h in hashes)
        route=all(r['pass_route'] for r in routes)
        speed=(wins>=3 and saving>0) if pairs else None
        obj=dict(provenance=conf,exits=exits,attempt=str(d),ledger_sha256={f.name:sha(f) for f in sorted(d.glob('*.csv'))},
            vectors=len(hashes),vector_matches=sum(h['matches_v2_stock'] and h['matches_v2_exact'] for h in hashes),hash_gate=numerical,
            route_observations=len(routes),route_gate=route,means_ms={arm:mean(r['ms_token'] for r in tr if r['arm']==arm) for arm in cp} if tr else {},
            wins=wins,pairs=len(pairs),mean_ms_saved=saving,performance_gate=speed,accepted=numerical and route and speed is not False)
        dump(d/'summary.json',obj);dump(p/'summary.json',obj);note('RC complete',scope,obj['accepted'])
    except Exception as e:
        dump(d/'failure.json',dict(time=now(),kind=type(e).__name__,detail=str(e)));raise

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=STUDIES);run(ap.parse_args().stage)
