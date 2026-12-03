"""Run one sealed Step 19 complete-model comparison while holding the shared hardware lock."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
KERNELS = Path('/private/tmp/step19-kernels/v2')
SECOND = Path('/private/tmp/step19-fixture')
FROZEN = Path('/private/tmp/step18-finaldepth/results')
JOINT = Path('/private/tmp/step18-joint')
HISTORIC = Path('/private/tmp/nnjava-step14-4k')
FIX = HISTORIC / 'repo/benchmarks/step13-context/fixtures'
NATIVE = HISTORIC / 'session/build/native'
sys.path.insert(0, str(ROOT / 'support'))
from step13_reference import Engine, MODEL
from score import VOCAB, logits, metrics

STAGES = {'legacy32':32768,'independent32':32768,'control4':4096,'resident32':32768,'control4-repeat':4096}
ARM = {'A':'stock','B':'exact','C':'wide','D':'native'}
WILLIAMS = ('ABDC','BCAD','CDBA','DACB')
SIX = ('ABC','CBA','BCA','ACB','CAB','BAC')

def now():
    return datetime.now(timezone.utc).isoformat()

def note(*msg):
    print(now(), *msg, flush=True)

def read(path):
    return json.loads(Path(path).read_text())

def dump(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))

def write(path, items):
    if not items:
        return
    tmp=path.with_suffix('.tmp')
    keys = list(dict.fromkeys(k for r in items for k in r))
    with tmp.open('w',newline='') as stream:
        w=csv.DictWriter(stream,keys,lineterminator='\n')
        w.writeheader()
        w.writerows(items)
    tmp.replace(path)

def schedule(resident, fork):
    groups=SIX if resident else WILLIAMS
    groups=groups if fork==1 else tuple(s[::-1] for s in reversed(groups))
    seq=[[ARM[c] for c in group] for group in groups]
    arms={'stock','exact','wide'} if resident else set(ARM.values())
    assert all(set(group)==arms for group in seq)
    for i in range(len(arms)):
        assert len(set(Counter(g[i] for g in seq).values()))==1
    adj=Counter(p for group in seq for p in zip(group,group[1:]))
    assert set(adj)==set(itertools.permutations(arms,2)) and len(set(adj.values()))==1
    return seq

def capture_dir(root,arm,resident):
    return (root/'model'/arm) if resident else (root/arm)

def read_complete(root, pair):
    sets=sorted((root/f'set-{pair}').glob('attempt-*/complete.json'),key=lambda f:int(f.parent.name.split('-')[1]))
    return [(p.parent,read(p)) for p in sets]

def archived(depth,engine):
    return FROZEN/'pair-1'/{(4096,'stock'):'A',(4096,'native'):'B',(32768,'stock'):'C',(32768,'native'):'D'}[depth,engine]

def verified_origins(folder, cp):
    expected={'LlamaModel':0,'MetalGraph':0,'GpuCommandEncoder':1,'MetalDriver':2,'QuantizedGemm':3,
              'Rope':3,'AttentionF16':3,'BlockQuant':4,'Vector3f':5}
    seen={}
    for r in rows(folder/'origins.csv'):
        seen[r['class'].split('.')[-1]]=Path(r['jar']).resolve()
    if seen!={k:Path(cp[v]).resolve() for k,v in expected.items()}:
        raise ValueError(f'Runtime class origins {folder}: {seen}')

def score_log_prob(values,target):
    peak=max(values)
    return (values[target]-peak)-math.log(math.fsum(math.exp(x-peak) for x in values))

def provenance(stage):
    pins=read(ROOT/'package-seal.json')
    for path,digest in pins.items():
        if sha(path)!=digest:raise ValueError('Changed replay-safe executable or package manifest '+path)
    source=read(FROZEN/'provenance.json')['files']
    selected=read(KERNELS/'arms.json')
    base=read(JOINT/'arms.json')['both']
    cp={k:[str(Path(f).resolve()) for f in selected[k]] for k in ('stock','exact','wide')}
    flags=read(KERNELS/'flags.json') if (KERNELS/'flags.json').exists() else {k:[] for k in cp}
    for k,paths in cp.items():
        if len(paths)!=len(base) or any(sha(p)!=sha(base[i]) for i,p in enumerate(paths) if i!=3):
            raise ValueError('Unexpected package difference: '+k)
        if k=='stock' and sha(paths[3])!=sha(base[3]): raise ValueError('Stock primitives changed')
        if not isinstance(flags.get(k),list):raise ValueError('Flags for '+k)
    if len({sha(cp[k][3]) for k in cp})!=3:raise ValueError('Expected three distinct primitive JARs')
    if stage=='resident32':
        cp['model']=[str(Path(p).resolve()) for p in read(KERNELS/'crossover.json')]
        if len(cp['model'])!=len(base) or any(sha(p)!=sha(base[i]) for i,p in enumerate(cp['model']) if i!=3):
            raise ValueError('Crossover must change only the primitives runtime')
        # Intermediate graphs are from the same package design. Packaged output confirmation is scored after both stages.
    depth=STAGES[stage]
    token_file=(SECOND/'tokens-32768.csv') if stage=='independent32' else FIX/f'tokens-{depth}.csv'
    ids=[int(r['input_token']) for r in rows(token_file)]
    if len(ids)!=depth+128 or ids[0]!=128000 or any(not 0<=x<VOCAB for x in ids):raise ValueError('Invalid IDs')
    files={str(p):sha(p) for p in [MODEL,NATIVE,token_file,Path('/opt/homebrew/opt/llama.cpp/lib/libllama.dylib'),Path('/opt/homebrew/opt/ggml/libexec/libggml-metal.so')]}
    for k,h in files.items():
        if k==str(token_file) and stage=='independent32':continue
        if source.get(k)!=h:raise ValueError('Changed frozen input '+k)
    for p,h in read(ROOT/'frozen.json').items():
        if sha(p)!=h:raise ValueError('Changed harness/input '+p)
    executable_pins=read(KERNELS/'artifacts.json')
    for items in cp.values():
        for p in items:
            files[p]=sha(p)
            if executable_pins.get(p)!=files[p]:raise ValueError('Changed measured executable '+p)
    for p in [KERNELS/'arms.json',KERNELS/'flags.json',KERNELS/'artifacts.json',KERNELS/'crossover.json']:
        files[str(p)]=sha(p)
    if stage=='independent32':
        if sha(token_file)!='f6459fe7fd15fc4442810278d29ba37a6f0ddde76aee15e1290c6489bd17e6e0':raise ValueError('Second prompt changed')
        for p in [SECOND/'frozen.json',SECOND/'native-summary.json',SECOND/'native-vectors.csv']:files[str(p)]=sha(p)
    files[str(ROOT/'package-seal.json')]=sha(ROOT/'package-seal.json')
    return {'stage':stage,'depth':depth,'files':files,'arms':cp,'flags':flags,'tokens':str(token_file),
            'harness':sha(ROOT/'frozen.json'),'schedules':[schedule(stage=='resident32',i) for i in (1,2)]},ids

def tally(timer, fork, block, slot, before, arm, total, ns):
    return dict(fork=fork,block=block,slot=slot,prior=before,arm=arm,start=timer,end=now(),
                total_ns=total,ms_token=total/128e6,first_ms=ns[0]/1e6,early_ms=mean(ns[1:64])/1e6,late_ms=mean(ns[64:])/1e6)

def capture_hashes(stage,d,fork,arms,previous):
    resident=stage=='resident32';depth=STAGES[stage];values=[]
    old=rows(FROZEN/'hashes.csv')
    priorhash={(r['engine'],int(r['position'])):r['sha256'] for r in old if int(r['pair'])==1 and int(r['depth'])==depth}
    for pos in range(depth-1,depth+128):
        name=f'logits-{pos}.f32'
        stock=sha(capture_dir(d,'stock',resident)/name)
        for arm in arms:
            path=capture_dir(d,arm,resident)/name
            if path.stat().st_size!=VOCAB*4: raise ValueError('Incomplete vector '+str(path))
            got=sha(path)
            prev=sha(capture_dir(previous,arm,resident)/name) if previous else ''
            ref=''
            if stage!='independent32' and arm in ('stock','native'):
                ref=priorhash['llama' if arm=='native' else 'nnjava',pos]
            if stage=='independent32' and arm=='native':
                ref=sha(SECOND/'native'/name)
            if arm=='exact' or (arm=='wide' and (depth==4096 or pos==depth-1)):
                ref=stock
            values.append(dict(fork=fork,arm=arm,position=pos,sha256=got,stock_sha256=stock,expected_sha256=ref,
                               replicate_sha256=prev,expected_match=not ref or ref==got,replicate_match=not prev or prev==got))
    return values

def compute_metrics(stage,d,fork,ids):
    resident=stage=='resident32';depth=STAGES[stage];values=[]
    native=archived(depth,'native') if resident else d/'native'
    for pos in range(depth-1,depth+128):
        f=f'logits-{pos}.f32'
        words={a:logits(capture_dir(d,a,resident)/f) for a in ('stock','exact','wide')}
        words['native']=logits(native/f)
        target=ids[pos+1] if pos+1<len(ids) else None
        probs={}
        by_digest={}
        def lp(a):
            v,h=words[a]
            if target is None:return ''
            if h not in probs:probs[h]=score_log_prob(v,target)
            return probs[h]
        for a,b in [('native','stock'),('native','exact'),('native','wide'),('stock','wide')]:
            v,h=words[a];w,j=words[b]
            key=(h,j)
            if key not in by_digest:by_digest[key]=metrics(v,w)
            metric=by_digest[key]
            l1,l2=lp(a),lp(b)
            values.append(dict(fork=fork,position=pos,reference=a,candidate=b,reference_sha256=h,candidate_sha256=j,
                input_token=ids[pos],next_input_id=target,reference_next_log_prob=l1,candidate_next_log_prob=l2,
                delta_next_nll=(l1-l2 if target is not None else ''),**metric))
    return values

def do_set(stage,root,fork,prov,ids,previous,fd):
    box=root/f'set-{fork}';box.mkdir(exist_ok=True)
    d=box/f'attempt-{len(list(box.glob("attempt-*")))+1}';d.mkdir()
    dump(d/'provenance.json',prov)
    resident=stage=='resident32';depth=STAGES[stage]
    cp=prov['arms'];flags=prov['flags'];fixture=prov['tokens'];pairs=prov['schedules'][fork-1]
    times=[];tokens=[];prefix=[];condition=[]
    def cond(block,event):
        thermal=subprocess.run(['/private/tmp/step13-20261128/context/build/thermal'],capture_output=True,text=True)
        swap=subprocess.run(['sysctl','-n','vm.swapusage'],capture_output=True,text=True)
        condition.append(dict(fork=fork,block=block,event=event,utc=now(),thermal=thermal.stdout.strip(),swap=swap.stdout.strip()))
        write(d/'conditions.csv',condition)
    try:
        with ExitStack() as stack:
            engines={}
            choices=['model'] if resident else (['stock','native','wide','exact'] if fork==1 else ['exact','wide','native','stock'])
            for arm in choices:
                out=d/arm;out.mkdir()
                if arm=='native':cmd=[NATIVE,'context',MODEL,fixture,out,depth]
                else:
                    cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g',*flags.get(arm,[]),'-cp',':'.join([str(ROOT/'classes'),*cp[arm]]),
                         'Resident19',MODEL,fixture,out,depth]
                    if resident:cmd.append('crossover')
                note(stage,'set',fork,'loading',arm)
                e=Engine(stack,cmd,out/'engine.log',fd);engines[arm]=e
                if arm!='native':verified_origins(out,cp[arm])
                log=(out/'engine.log').read_text()
                if arm=='native' and 'offloaded 33/33 layers to GPU' not in log:raise ValueError('Native GPU offload')
                hit=re.findall(r'(?:public|context)-prefix-ns (\d+)',log)
                if len(hit)!=1:raise ValueError('Prefix timer '+str(out))
                prefix.append(dict(fork=fork,arm=arm,load_slot=len(engines),prefix_ns=int(hit[0])))
                write(d/'prefix.csv',prefix)
                if resident:
                    for a in ('stock','exact','wide'):
                        e.send('select-'+a);e.run('capture')
                else:e.run('capture')
            for block,order in enumerate(pairs,1):
                cond(block,'before')
                for slot,arm in enumerate(order,1):
                    e=engines['model'] if resident else engines[arm]
                    if resident:e.send('select-'+arm)
                    e.run('warm');start=now();total,*ns=e.run('bench')
                    row=tally(start,fork,block,slot,order[slot-2] if slot>1 else '',arm,total,ns)
                    times.append(row)
                    tokens.extend(dict(fork=fork,block=block,slot=slot,arm=arm,position=depth+i,wall_ns=t) for i,t in enumerate(ns))
                    write(d/'trajectories.csv',times);write(d/'tokens.csv',tokens)
                cond(block,'after');note(stage,'set',fork,'block',block,order)
        exit_codes={arm:engine.proc.returncode for arm,engine in engines.items()}
        dump(d/'process-exits.json',exit_codes)
        if any(code!=0 for code in exit_codes.values()):raise RuntimeError('Process failed on orderly model/submission close: '+str(exit_codes))
        hashes=capture_hashes(stage,d,fork,pairs[0],previous)
        write(d/'hashes.csv',hashes)
        # If set 2 reproduced every byte, reuse the first set's exact metrics under its accompanying hash ledger.
        if previous and all(v['replicate_match'] for v in hashes):
            accuracy=[dict(v,fork=fork) for v in rows(previous/'agreement.csv')]
        else:accuracy=compute_metrics(stage,d,fork,ids)
        write(d/'agreement.csv',accuracy)
        ledger={f.name:sha(f) for f in sorted(d.glob('*.csv'))}
        dump(d/'complete.json',dict(provenance=sha(d/'provenance.json'),ledgers=ledger,finished=now()))
        return d
    except Exception as e:
        dump(d/'failure.json',dict(error=str(e),type=type(e).__name__,time=now()))
        raise

def run(stage):
    if stage not in STAGES:raise ValueError(stage)
    root=ROOT/'results'/stage;root.mkdir(parents=True,exist_ok=True)
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    if not os.path.samestat(os.fstat(fd),lock.stat()):raise ValueError('Missing common hardware lock')
    prov,ids=provenance(stage)
    prev=None
    used=[]
    for fork in (1,2):
        old=read_complete(root,fork)
        if old:
            d,status=old[-1]
            if read(d/'provenance.json')!=prov or sha(d/'provenance.json')!=status['provenance'] or any(sha(d/n)!=h for n,h in status['ledgers'].items()):
                raise ValueError('Attempt provenance/ledger changed '+str(d))
        else:d=do_set(stage,root,fork,prov,ids,prev,fd)
        used.append(d);prev=d
    dump(root/'accepted-attempts.json',list(map(str,used)))
    for name in ('trajectories','tokens','prefix','agreement','hashes','conditions'):
        write(root/(name+'.csv'),[r for d in used for r in rows(d/(name+'.csv'))])
    from results import summarize
    summary=summarize(root,stage)
    dump(root/'summary.json',summary)
    note(stage,summary['timing'],summary['numerics'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=STAGES);args=p.parse_args();run(args.stage)
