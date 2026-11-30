"""Recalculate paired wall time, precision bounds and fixture likelihood comparisons from the model ledgers."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean,median

def rows(p):
    with Path(p).open(newline='') as stream:return list(csv.DictReader(stream))

def write(p,items):
    if not items:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in items for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(items)

def good(x):return x in ('True','1',True,1)
def summarize(root,stage):
    t=rows(root/'trajectories.csv');tokens=rows(root/'tokens.csv');h=rows(root/'hashes.csv');acc=rows(root/'agreement.csv');p=rows(root/'prefix.csv')
    resident=stage=='resident32';depth=4096 if stage.startswith('control4') else 32768
    arm_names=['stock','exact','wide']+([] if resident else ['native'])
    blocks=6 if resident else 4
    assert len(t)==2*blocks*len(arm_names) and len(tokens)==128*len(t) and len(h)==2*len(arm_names)*129 and len(acc)==2*129*4
    for s in ('1','2'):
        ts=[v for v in t if v['fork']==s]
        for arm in arm_names:
            slots=Counter(int(v['slot']) for v in ts if v['arm']==arm);assert set(slots)==set(range(1,len(arm_names)+1)) and len(set(slots.values()))==1
        adj=Counter((v['prior'],v['arm']) for v in ts if v['prior'])
        assert len(adj)==len(arm_names)*(len(arm_names)-1) and len(set(adj.values()))==1
    indexed={(v['fork'],v['block'],v['arm']):v for v in t}
    assert len(indexed)==len(t)
    raw={}
    for r in tokens:raw.setdefault((r['fork'],r['block'],r['arm']),[]).append(r)
    for k,rs in raw.items():
        assert [int(r['position']) for r in rs]==list(range(depth,depth+128))
        assert .98<=sum(int(v['wall_ns']) for v in rs)/int(indexed[k]['total_ns'])<=1
    times={a:mean(int(r['total_ns'])/128e6 for r in t if r['arm']==a) for a in arm_names}
    measurements={a:dict(ms_token=x,tok_s=1000/x,response_s=x*.128,
        prefix_s=[int(v['prefix_ns'])/1e9 for v in p if v['arm']==('model' if resident else a)]) for a,x in times.items()}
    pairs=[];timing={}
    for a in ('exact','wide'):
        z=[]
        for f in ('1','2'):
            for i in range(1,blocks+1):
                x,y=indexed[f,str(i),'stock'],indexed[f,str(i),a]
                z.append(dict(arm=a,fork=int(f),block=i,baseline_first=int(x['slot'])<int(y['slot']),
                    saved_ms=(int(x['total_ns'])-int(y['total_ns']))/128e6,ratio=int(y['total_ns'])/int(x['total_ns']),
                    first_ms=float(x['first_ms'])-float(y['first_ms']),early_ms=float(x['early_ms'])-float(y['early_ms']),
                    late_ms=float(x['late_ms'])-float(y['late_ms'])))
        pairs.extend(z)
        vals=[r['saved_ms'] for r in z]
        sets=[mean(r['saved_ms'] for r in z if r['fork']==f) for f in (1,2)]
        ratio=times[a]/times['stock']
        set_ratio=[mean(int(r['total_ns']) for r in t if r['fork']==f and r['arm']==a)/mean(int(r['total_ns']) for r in t if r['fork']==f and r['arm']=='stock') for f in ('1','2')]
        wins=sum(v>0 for v in vals)
        timing[a]=dict(mean_saved_ms=mean(vals),median_saved_ms=median(vals),wins=wins,pairs=len(z),fork_saved_ms=sets,
            order_saved_ms={key:mean(r['saved_ms'] for r in z if r['baseline_first']==value) for key,value in [('stock_first',True),('candidate_first',False)]},
            min_saved_ms=min(vals),max_saved_ms=max(vals),pooled_ratio=ratio,fork_ratios=set_ratio,
            early_saved_ms=mean(r['early_ms'] for r in z),late_saved_ms=mean(r['late_ms'] for r in z))
        if depth==4096:timing[a]['no_regression_gate']=ratio<=1.01 and max(set_ratio)<=1.02
        elif not resident:timing[a]['speed_gate']=wins>=7 and min(sets)>0
    write(root/'pairs.csv',pairs)
    numeric={}
    for arm in arm_names:
        subset=[r for r in h if r['arm']==arm]
        numeric[arm]=dict(frozen_fail_positions=sorted({int(r['position']) for r in subset if not good(r['expected_match'])}),
                replication_fail_positions=sorted({int(r['position']) for r in subset if not good(r['replicate_match'])}),
                distinct_positions_equal_stock=len({int(r['position']) for r in subset if r['fork']=='1' and r['sha256']==r['stock_sha256']}))
        for ref in ('native','stock'):
            m=[v for v in acc if v['reference']==ref and v['candidate']==arm and v['fork']=='1']
            if not m:continue
            all_m=[v for v in acc if v['reference']==ref and v['candidate']==arm]
            failures=[dict(position=int(v['position']),checks=v['failed_checks'],fork=int(v['fork'])) for v in all_m if v['verdict']!='PASS']
            fields={'rows':len(m),'all_pass':not failures,'failures':failures,'both_sets':len(all_m)}
            if all(v.get('top1_agrees','')!='' for v in m):
                ll=[float(v['delta_next_nll']) for v in m if v['delta_next_nll']!='']
                fields.update(top1_matches=sum(good(v['top1_agrees']) for v in m),worst_kl=max(float(v['kl_ref_candidate_nats']) for v in m),
                  worst_rms=max(float(v['rms_logits']) for v in m),worst_max_abs=max(float(v['max_abs_logits']) for v in m),
                  mean_delta_nll=mean(ll),sum_delta_nll=sum(ll),worst_abs_delta_nll=max(map(abs,ll)))
            numeric[arm][ref]=fields
    close_source=[v for v in acc if v['reference']=='native' and v['candidate']=='stock' and v['fork']=='1' and v.get('ref_top1_margin','')!='']
    min_ten={int(r['position']) for r in sorted([r for r in close_source if r['next_input_id']!=''],key=lambda x:(float(x['ref_top1_margin']),int(x['position'])))[:10]}
    at_tenth={int(r['position']) for r in close_source if float(r['ref_top1_margin'])<=.1}
    min_eight={int(r['position']) for r in sorted(close_source,key=lambda x:(float(x['ref_top1_margin']),int(x['position'])))[:8]}
    close=[dict(v,margin_le_0_1=int(v['position']) in at_tenth,nearest_ten_supervised=int(v['position']) in min_ten,
                nearest_eight_native=int(v['position']) in min_eight) for v in acc if v['fork']=='1' and v['reference']=='native' and int(v['position']) in at_tenth|min_ten|min_eight]
    write(root/'close-positions.csv',close)
    for a in ('exact','wide'):
        checks=numeric[a]
        passport=not checks['frozen_fail_positions'] and not checks['replication_fail_positions'] and checks['native']['all_pass']
        if a=='wide':passport=passport and checks['stock']['all_pass']
        if a=='exact':passport=passport and checks['distinct_positions_equal_stock']==129
        checks['candidate_numerical_gate']=passport
    return dict(stage=stage,depth=depth,arms=measurements,timing=timing,numerics=numeric,
        close_margins_le_0_1=sorted(at_tenth),smallest_ten_supervised_margin_positions=sorted(min_ten),smallest_eight_margin_positions=sorted(min_eight),
        whole_response_count=len(t),timed_call_count=len(tokens),hash_count=len(h),metrics_count=len(acc))
