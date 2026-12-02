"""Sparse 4K role timings and independently calibrated coverage on the installed Step 19 package."""
from collections import Counter,defaultdict
from contextlib import ExitStack
from statistics import mean,median
import math
from common import *

BASE=Path('/private/tmp/step19/trace')
BRIDGE=BASE/'bridge/libstep15metal.dylib'
NATIVE_DIAG=Path('/private/tmp/nnjava-step15-4k/native/native')
LAYOUT=Path('/private/tmp/nnjava-step15-4k/results/native-timeline/catalog/weight-layout.csv')
FORMATS=Path('/private/tmp/nnjava-step15-4k/native/step11-nodes.csv')
JAVA_ROLES=('norm','qkv','qkv','qkv','rope','rope','kv_write','attention','attention','out_residual','norm','ffn_up_gate','ffn_down')
REF=M19/'rc-results/control4/attempt-1/exact'
def brackets(commands,times):
    answer=[]
    for i,word in enumerate(commands):
        if word=='trace' or word.startswith('light:'):
            assert commands[i-1]==commands[i+1]=='bench'
            left,middle,right=[ns/128e6 for ns in times[i-1:i+2]]
            answer.append(dict(trace=word,before_ms=left,profiled_ms=middle,after_ms=right,ratio=middle/mean([left,right])))
    assert len(answer)==2
    return answer
def java_capture(d,fd):
    env={**os.environ,'STEP19_ATTENTION_LABEL':'attention.decode','STEP19_SPLIT':'256'}
    args=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-Ddynamisgpu.metal.library='+str(BRIDGE),'-cp',':'.join([str(BASE/'classes'),*CP]),'Timeline',MODEL,FIX/'tokens-4096.csv',d,REF,4096]
    commands=['warm','bench','light:0','bench','light:16','bench']
    capture(REF,'nnjava',4096)
    with ExitStack() as stack:
        engine=Engine(stack,['env',*(k+'='+env[k] for k in ['STEP19_ATTENTION_LABEL','STEP19_SPLIT']),*args],d/'engine.log',fd)
        times=[int(engine.send(word)[0]) for word in commands]
    assert engine.proc.returncode==0
    calls=[v for v in rows(d/'calls.csv') if v['request'].startswith('light:')]
    assert len(calls)==256 and len({(x['request'],x['offset']) for x in calls})==256
    for x in calls:
        assert [int(x[k]) for k in ('checked','batches','dispatches','labels','shapes','weights','sampled')]==[1,1,418,418,65,225,15],x
        assert min(int(x[k]) for k in ('anchor_gpu','anchor_cpu','gpu_ns'))>0
    splits=defaultdict(list);strata=defaultdict(list)
    ci={(int(x['trial']),int(x['offset'])):x for x in calls}
    for x in rows(d/'intervals.csv'):
        trial,offset,ordinal=[int(x[k]) for k in ('trial','offset','ordinal')]
        a=ci[trial,offset]; start,end=[int(x[k]) for k in ('start_ns','end_ns')]
        if not (0<=start<end<=int(a['anchor_cpu'])+1):raise ValueError('Java interval outside calibrated clock anchor')
        assert ordinal>=416 or ordinal//13==int(a['stratum'])
        strata[ordinal].append((end-start)/1e6);splits[trial,offset].append(ordinal)
    assert len(splits)==256 and all(len(set(s))==15 for s in splits.values())
    assert set(strata)==set(range(418)) and all(len(vals)==(256 if k>=416 else 8) for k,vals in strata.items())
    roles=defaultdict(list);detail=[]
    for ordinal,vals in sorted(strata.items()):
        role=JAVA_ROLES[ordinal%13] if ordinal<416 else ('norm' if ordinal==416 else 'vocab')
        detail.append(dict(ordinal=ordinal,role=role,count=len(vals),mean_ms=mean(vals)))
        roles[role].append(detail[-1])
    write(d/'strata.csv',detail)
    return [dict(role=k,weighted_ms=sum(x['mean_ms'] for x in v),total_strata=len(v),sampled_strata=len(v),fraction=1.0,samples=sum(x['count'] for x in v)) for k,v in sorted(roles.items())],brackets(commands,times)
def native_role(name):
    rr=set(name.split('+'))
    if rr<={'attn_q','attn_k','attn_v'}:return 'qkv'
    if rr<={'ffn_up','ffn_gate','ffn_activation'}:return 'ffn_up_gate'
    return {'attn_output':'out_projection','vocab':'vocab','ffn_down':'ffn_down','attention':'attention','other':'other'}.get(name,name)
def native_capture(d,fd):
    commands=['capture','warm','bench','trace','bench','trace','bench']
    times=[]
    with ExitStack() as stack:
        e=Engine(stack,['env','DG15_NO_CALLBACK=1','DG15_LAYOUT='+str(LAYOUT),NATIVE_DIAG,'context',MODEL,FIX/'tokens-4096.csv',d,4096],d/'engine.log',fd)
        for word in commands:
            times.append(e.run(word)[0])
            if word=='capture':write(d/'hashes.csv',capture(d,'llama',4096))
    assert e.proc.returncode==0 and 'offloaded 33/33 layers to GPU' in (d/'engine.log').read_text()
    def key(x):return tuple(x[k] for k in ['role','metal_function','bound_weights','gx','gy','gz','tx','ty','tz'])
    total=Counter()
    for x in rows(d/'inventory.csv'): total[key(x)]+=int(x['dispatches'])
    assert not any('unmapped' in k[0] or 'ambiguous' in k[2] for k in total)
    names={w for k in total for w in k[2].split('|') if w.endswith('.weight')}
    required={x['operand0'] for x in rows(FORMATS) if x['op']=='MUL_MAT' and x['operand0'].endswith('.weight')}
    assert required<=names
    cov={(x['trial'],x['offset']):x for x in rows(d/'coverage.csv')}
    cal={(x['trial'],x['offset']):x for x in rows(d/'calibration.csv')}
    counter={(x['trial'],x['offset'],x['slot']):x for x in rows(d/'samples.csv')}
    assert len(cov)==len(cal)==256 and cov.keys()==cal.keys()
    assert sum(int(c['dispatches']) for c in cov.values())==sum(total.values())
    assert sum(int(c['selected_dispatches']) for c in cov.values())==len(counter)
    vals=defaultdict(list);seen=set()
    for x in rows(d/'dispatches.csv'):
        if x['sampled']!='1':continue
        c=cal[x['trial'],x['offset']];j=(x['trial'],x['offset'],x['sample_slot'])
        assert j not in seen;seen.add(j);y=counter[j]
        a,b=map(int,[c['gpu_start_ticks'],c['gpu_end_ticks']]);lo,hi=map(int,[y['gpu_start_tick'],y['gpu_end_tick']])
        assert a<=lo<hi<=b
        ns=(hi-lo)*(int(c['cpu_end_ns'])-int(c['cpu_start_ns']))/(b-a)
        assert ns>0 and math.isclose(ns,float(x['gpu_ns']),rel_tol=1e-10)
        vals[key(x)].append(ns)
    assert seen==set(counter)
    roles=defaultdict(list);desc=[]
    for k,n in sorted(total.items()):
        role=native_role(k[0]);xs=vals[k]
        desc.append(dict(role=role,signature=' / '.join(k),calls_across_traces=n,samples=len(xs),weighted_ms=n*mean(xs)/256e6 if xs else 0))
        roles[role].append(desc[-1])
    write(d/'strata.csv',desc)
    return [dict(role=k,weighted_ms=sum(x['weighted_ms'] for x in v),total_strata=len(v),sampled_strata=sum(x['samples']>0 for x in v),fraction=sum(x['calls_across_traces'] for x in v if x['samples'])/sum(x['calls_across_traces'] for x in v),samples=sum(x['samples'] for x in v)) for k,v in sorted(roles.items())],brackets(commands,times)
def run(name):
    if name not in ['nnjava','llama']:raise ValueError(name)
    fd=lockfd();pin(read(ROOT/'profile-pins.json'))
    base=ROOT/'results'/'profile'/name;base.mkdir(parents=True,exist_ok=True)
    if (base/'complete.json').exists():
        x=read(base/'complete.json');pin(x['outputs']);assert x['frozen']==sha(ROOT/'profile-pins.json');return
    d=base/f'attempt-{len(list(base.glob("attempt-*")))+1}';d.mkdir()
    dump(d/'inputs.json',dict(engine=name,depth=4096,frozen=sha(ROOT/'profile-pins.json'),start=utc()))
    profiled,bs=(java_capture if name=='nnjava' else native_capture)(d,fd)
    admitted=(.9<=median(x['ratio'] for x in bs)<=1.1) and all(.85<=x['ratio']<=1.15 for x in bs)
    write(d/'roles.csv',profiled);write(d/'brackets.csv',bs)
    output={str(p):sha(p) for p in d.iterdir() if p.suffix in ('.csv','.json')}
    dump(base/'complete.json',dict(engine=name,scope='4K',frozen=sha(ROOT/'profile-pins.json'),attempt=str(d),brackets_pass=admitted,roles=profiled,brackets=bs,outputs=output))
if __name__=='__main__':run(sys.argv[1])
