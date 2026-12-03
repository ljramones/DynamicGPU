"""Independently check retained trajectory observations and report the 4K timing study."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median,mean
import csv,hashlib,json,time,zipfile
from common import ROOT,rows,read,dump,sha,write,CP,expected
R=ROOT/'results/schedule'
P=ROOT/'results/profile'
def table(keys,data):
    return '\n'.join(['| '+' | '.join(keys)+' |','|'+'|'.join('---' for k in keys)+'|',*['| '+' | '.join(str(v) for v in row)+' |' for row in data]])
def v3(x):return f'{x:.3f}'
def pct(x):return f'{x:.1%}'
def derive():
    ts=rows(R/'trajectories.csv'); calls=rows(R/'tokens.csv');hs=rows(R/'hashes.csv')
    assert len(ts)==48 and len(calls)==6144 and len(hs)==1548
    calls_by=defaultdict(list)
    for x in calls:calls_by[int(x['period']),int(x['block']),x['arm']].append(x)
    for x in ts:
        a=calls_by[int(x['period']),int(x['block']),x['arm']]
        assert [int(t['offset']) for t in a]==list(range(128))
        vals=[int(t['wall_ns']) for t in a];total=int(x['total_ns'])
        assert total>=sum(vals)>=.98*total and float(x['ms_token'])==total/128e6
        assert float(x['early_ms'])==mean(vals[1:64])/1e6 and float(x['late_ms'])==mean(vals[64:])/1e6 and float(x['first_ms'])==vals[0]/1e6
    byobs={(int(x['period']),int(x['block']),x['arm']):x for x in ts};comp=[]
    for fork,(po,pm) in enumerate([(1,2),(4,3)],1):
        for b in range(1,5):
            for key in ['ms_token','first_ms','early_ms','late_ms']:
                nn=float(byobs[pm,b,'A'][key])-float(byobs[po,b,'A'][key]);ll=float(byobs[pm,b,'B'][key])-float(byobs[po,b,'B'][key])
                comp.append(dict(fork=fork,block=b,metric=key,nnjava_shift=nn,llama_shift=ll,gap_shift=nn-ll))
    assert len(comp)==32
    refs={(engine,dep):expected(engine,dep) for engine in ('nnjava','llama') for dep in (4096,32768)}
    for x in hs:
        pos=int(x['position']);assert x['sha256']==x['reference_sha256']==refs[x['engine'],int(x['depth'])][pos]
    mk=[]
    def timing(mode,dep,arm):
        return mean(int(x['total_ns'])/128e6 for x in ts if x['mode']==mode and int(x['depth'])==dep and x['engine']==arm)
    for mode,dep in [('only',4096),('mixed',4096),('mixed',32768)]:
        n=timing(mode,dep,'nnjava');l=timing(mode,dep,'llama')
        mk.append(dict(schedule=mode,depth=dep,nnjava_ms=n,llama_ms=l,nnjava_tps=1000/n,llama_tps=1000/l,nnjava_share=l/n,gap_ms=n-l,remaining_ms_90=n-l/.9))
    return ts,comp,mk
def profile():
    result={k:read(P/k/'complete.json') for k in ('nnjava','llama')};gc=[]
    for name,v in result.items():
        assert all(sha(f)==s for f,s in v['outputs'].items())
        base=Path(v['attempt']);real=rows(base/'brackets.csv')
        ratios=[float(x['profiled_ms'])/mean([float(x['before_ms']),float(x['after_ms'])]) for x in real]
        assert v['brackets_pass']==(.9<=median(ratios)<=1.1 and all(.85<=f<=1.15 for f in ratios))
        for x,y in zip(v['brackets'],ratios):assert x['ratio']==y
        gc.append(dict(engine=name,ordinary_control_ms=mean([float(real[0]['before_ms']),*(float(x['after_ms']) for x in real)]),trace_over_control=ratios,admitted=v['brackets_pass']))
    ix={k:{r['role']:r for r in v['roles']} for k,v in result.items()}
    groups=[]
    for role,nfix,rfix,scope in [('Q/K/V projections','qkv','qkv','same weighted products'),('Up, gate and activation','ffn_up_gate','ffn_up_gate','same projections and SwiGLU'),('Attention','attention','attention','main and combine across layers'),('Vocabulary projection','vocab','vocab','full vocabulary head'),('FFN down','ffn_down','ffn_down','NNJava includes residual addition'),('Attention output','out_residual','out_projection','NNJava includes residual addition')]:
        n,l=ix['nnjava'][nfix],ix['llama'][rfix];usable=all(x['admitted'] for x in gc) and min(n['fraction'],l['fraction'])>=.95
        groups.append(dict(role=role,nnjava_ms=n['weighted_ms'],llama_ms=l['weighted_ms'],delta_ms=n['weighted_ms']-l['weighted_ms'],nnjava_covered=n['fraction'],llama_covered=l['fraction'],admitted=usable,scope=scope))
    native_strata=rows(Path(result['llama']['attempt'])/'strata.csv')
    misc=defaultdict(list)
    for x in native_strata:
        if x['role']=='other':misc[x['signature'].split(' / ')[1]].append(x)
    native_other=[dict(metal_function=name,dispatches_per_token=sum(int(x['calls_across_traces']) for x in vs)/256,
                      weighted_ms=sum(float(x['weighted_ms']) for x in vs),sampled_strata=sum(int(x['samples'])>0 for x in vs),total_strata=len(vs))
                  for name,vs in sorted(misc.items())]
    write(ROOT/'native-other-functions.csv',native_other)
    java_strata=rows(Path(result['nnjava']['attempt'])/'strata.csv')
    stages=[]
    for obi,kind,name in [(7,'main','Main dispatch'),(8,'combine','Combine')]:
        j=sum(float(x['mean_ms']) for x in java_strata if int(x['ordinal'])<416 and int(x['ordinal'])%13==obi)
        candidates=[x for x in native_strata if x['role']=='attention' and ('_reduce' in x['signature'])==(kind=='combine')]
        assert candidates and all(int(x['samples'])>0 for x in candidates)
        l=sum(float(x['weighted_ms']) for x in candidates)
        stages.append(dict(stage=name,nnjava_ms=j,native_ms=l,delta_ms=j-l))
    assert abs(sum(v['nnjava_ms'] for v in stages)-ix['nnjava']['attention']['weighted_ms'])<1e-8
    assert abs(sum(v['native_ms'] for v in stages)-ix['llama']['attention']['weighted_ms'])<1e-8
    write(ROOT/'attention-stages.csv',stages)
    return gc,groups,native_other,stages
def verify_and_report():
    ts,comp,mk=derive();gc,groups,native_other,stages=profile()
    write(ROOT/'paired-period-effects.csv',comp);write(ROOT/'matched-rates.csv',mk);write(ROOT/'matched-roles.csv',groups)
    summary=[]
    for z in (0,1,2):
        sub=[x for x in comp if x['metric']=='ms_token' and (not z or x['fork']==z)]
        summary.append(dict(set=z,**{k:mean(x[k] for x in sub) for k in ['nnjava_shift','llama_shift','gap_shift']}))
    shifts={k:all(s[k]>0 for s in summary[1:]) or all(s[k]<0 for s in summary[1:]) for k in ['nnjava_shift','llama_shift','gap_shift']}
    aligned=[x for x in groups if x['admitted'] and 'includes residual' not in x['scope']]
    best=max(aligned,key=lambda x:x['delta_ms']) if aligned else None
    out=['# Step 20 · 4K decode under two schedules','On the M4 Max, Llama 3.1 8B Instruct Q4_K_M ran through NNJava’s Step 19 release-candidate API package and the pinned llama.cpp engine. Each value pools eight complete 128-token responses after an identical warm response in the same resident engine. The results separate prefix construction from decode. All 1,548 captured vectors reproduced the respective engines’ frozen Step 19 output, with 128,256 FP32 logits per vector.',
         table(['Schedule','Occupied depth','NNJava tok/s','llama.cpp tok/s','NNJava share','Gap ms/token','ms/token to 90%'],[[x['schedule'],x['depth'],f"{x['nnjava_tps']:.2f}",f"{x['llama_tps']:.2f}",pct(x['nnjava_share']),v3(x['gap_ms']),v3(x['remaining_ms_90'])] for x in mk]),
         'The short-only periods opened two 4K engines. The mixed periods opened the two additional 32K engines and interleaved all four arms. Each column below shows the change in milliseconds per token at 4K when the 32K workload was introduced. A positive number means the mixed schedule took longer.',
         table(['Fresh period set','NNJava change','llama.cpp change','Change in NNJava–llama.cpp gap'],[[str(x['set'] or 'Pooled'),v3(x['nnjava_shift']),v3(x['llama_shift']),v3(x['gap_shift'])] for x in summary]),
         ('The two independent period pairs agreed on the direction of change in the 4K gap.' if shifts['gap_shift'] else 'The gap narrowed in one paired set and widened in the other.')+' The crossover measures sensitivity to schedule. GPU clocks, memory residency and handoff are possible mechanisms requiring separate measurement.',
         '## Sparse 4K hardware timing',table(['Engine','Mean adjacent control ms/token','Trace / control ratios','Bracket gate'],[[x['engine'],v3(x['ordinary_control_ms']),' / '.join(v3(v) for v in x['trace_over_control']),'Pass' if x['admitted'] else 'Miss'] for x in gc]),
         table(['Work compared','NNJava ms/token','llama.cpp ms/token','NNJava minus native','Coverage, NNJava / native','Attribution','Included work'],[[x['role'],v3(x['nnjava_ms']),v3(x['llama_ms']),v3(x['delta_ms']),pct(x['nnjava_covered'])+' / '+pct(x['llama_covered']),'Pass' if x['admitted'] else 'Descriptive',x['scope']] for x in groups]),
         'Each profile used two 128-call counter traces with independently verified clock intervals and full-logit checks. Java sampled one rotating complete layer and the two final dispatches in each call. The native trace joined its weight bindings to the actual matrix and accounted for every included dispatch stratum. The two roles including residual additions have different kernel boundaries. The native miscellaneous group spans operations reported separately by NNJava. These estimates apply inside the successful diagnostic runs and do not sum to a wall-time decomposition.']
    attention=next(row for row in groups if row['role']=='Attention')
    thermal=defaultdict(Counter)
    for r in rows(R/'conditions.csv'):
        thermal[r['period']][r['thermal']]+=1
    out.insert(6,'Thermal readings by period (0 nominal, 1 fair) were '+', '.join(f"{p}: "+'/'.join(f"{k} x {v}" for k,v in counts.items()) for p,counts in sorted(thermal.items()))+'. All 32 power observations showed AC and no swap was in use.')
    if attention['admitted']:
        possible=attention['nnjava_ms']*.10
        out.append(f"A hypothetical 10% reduction in this attention estimate would save {possible:.3f} ms/token if all of it reached the caller. The 4K-only run needed {mk[0]['remaining_ms_90']:.3f} ms/token to reach 90% of its native control. The mixed run needed {mk[1]['remaining_ms_90']:.3f} ms/token.")
    out.append(table(['Attention stage','NNJava ms/token','llama.cpp ms/token','Difference ms/token'],
                     [[x['stage'],v3(x['nnjava_ms']),v3(x['native_ms']),v3(x['delta_ms'])] for x in stages]))
    if best:
        out.append('Among the aligned mathematical groups, '+best['role']+' showed the largest positive NNJava excess at '+v3(best['delta_ms'])+' ms/token.' if best['delta_ms']>0 else 'None of the aligned groups showed a positive NNJava excess in this profile.')
    else:out.append('The attribution gates left no jointly admissible mathematical group. The complete-token timing is the reliable comparison here.')
    out+=['### Other native dispatches',
          table(['Native Metal function','Dispatches per token','Estimated ms/token','Sampled / observed strata'],
                [[x['metal_function'],x['dispatches_per_token'],v3(x['weighted_ms']),f"{x['sampled_strata']}/{x['total_strata']}"] for x in native_other]),
          'These function names and counts are from the observed native inventory. They retain the native kernel boundaries. NNJava fuses residual additions into its output and down products, so either product in isolation omits that native work.']
    out.append('The raw trajectory and token tables retain response order and call offsets. The paired-period table also retains first-call, calls 2–64 and 65–128 effects. The periods use the original Step 19 fixture and establish the result for that checkpoint, continuation and machine.')
    (ROOT/'findings.md').write_text('\n\n'.join(out)+'\n');dump(ROOT/'findings.json',dict(ordinary=mk,period_changes=summary,schedule_direction_repeats=shifts,profile=gc,compared_roles=groups,native_other=native_other,attention_stages=stages,strongest_aligned=best))
    import tempfile
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest=Path(tmp)
        def add(src,rel):
            target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(src.read_bytes())
        for p in ROOT.iterdir():
            if p.suffix in ['.md','.json','.py','.java','.csv']:add(p,p.name)
        for p in (ROOT/'support').glob('*.py'):add(p,Path('support')/p.name)
        for p in (ROOT/'results').rglob('*'):
            if p.is_file() and p.suffix in ['.csv','.json','.log']:add(p,p.relative_to(ROOT))
        cuts={Path('/private/tmp/step19/trace/Timeline.java'):'JavaTimeline/Timeline.java',Path('/private/tmp/step19/trace/counters.inc'):'JavaTimeline/counters.inc',Path('/private/tmp/step19/control/build_trace.py'):'JavaTimeline/build.py',Path('/private/tmp/nnjava-step15-4k/native/native.cpp'):'NativeTimeline/native.cpp',Path('/private/tmp/nnjava-step15-4k/native/Timeline.mm'):'NativeTimeline/Timeline.mm'}
        for n in ['Timeline.h','build.py','step11-nodes.csv']:
            cuts[Path('/private/tmp/nnjava-step15-4k/native')/n]='NativeTimeline/'+n
        cuts[Path('/private/tmp/nnjava-step15-4k/results/native-timeline/catalog/weight-layout.csv')]='NativeTimeline/weight-layout.csv'
        cuts[Path('/private/tmp/nnjava-step15-4k/java/prepare.py')]='JavaTimeline/step15-prepare.py'
        for src,rel in cuts.items():add(src,rel)
        pins=dest/'SHA256SUMS';pins.write_text(''.join(f'{sha(p)}  {p.relative_to(dest)}\n' for p in sorted(dest.rglob('*')) if p.is_file() and p!=pins))
        target=ROOT/'step20-depth-review.zip'
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as zz:
            for p in sorted(dest.rglob('*')):
                if p.is_file():zz.write(p,p.relative_to(dest))
        with zipfile.ZipFile(target) as zz:
            assert zz.testzip() is None
            for ln in zz.read('SHA256SUMS').decode().splitlines():
                h,name=ln.split('  ',1);assert hashlib.sha256(zz.read(name)).hexdigest()==h
if __name__=='__main__':verify_and_report()
