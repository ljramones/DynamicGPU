"""Recompute paired full-response and contiguous-window results using recorded token and boundary clocks."""
from collections import defaultdict
from statistics import mean,median
from run import rows,write,dump,read,sha,NAMES,SCOPES,schedule
def yes(x):return x is True or x=='True'
def analyze(scope,attempts,dst):
    data={}
    for n in ['trajectories','tokens','prefix','hashes','agreement','conditions']:
        data[n]=[v for d in attempts for v in rows(d/(n+'.csv'))]
        write(dst/(n+'.csv'),data[n])
    tr=data['trajectories'];ts=data['tokens'];assert len(tr)==24
    steps=int(tr[0]['steps']);assert len(ts)==24*steps
    arms=list(NAMES.values());by={}
    grouped=defaultdict(list)
    for t in ts:grouped[int(t['fork']),int(t['block']),t['arm']].append(t)
    slots={}
    for row in tr:
        f,b,a,slot=int(row['fork']),int(row['block']),row['arm'],int(row['slot'])
        assert a==schedule(scope,f)[b-1][slot-1]
        v=grouped[f,b,a];ns=[int(r['wall_ns']) for r in v];assert [int(r['call']) for r in v]==list(range(1,steps+1))
        total=int(row['total_ns']);assert .98<=sum(ns)/total<=1
        assert (f,b,a) not in slots; slots[f,b,a]=slot
        by[f,b,a,'response']=total/(1e6*steps)
        for i in range(0,steps,128):by[f,b,a,f'{i+1}-{i+128}']=mean(ns[i:i+128])/1e6
        if steps==512:by[f,b,a,'129-512']=mean(ns[128:])/1e6
    bands=['response']+([f'{i+1}-{i+128}' for i in range(0,steps,128)])+(['129-512'] if steps==512 else [])
    measurements=[];pairs=[];windows={}
    for band in bands:
        ms={a:mean(by[f,b,a,band] for f in (1,2) for b in range(1,5)) for a in arms}
        for a in arms:measurements.append(dict(band=band,arm=a,ms_token=ms[a],tok_s=1000/ms[a],native_share=ms['native']/ms[a],ms_to_90=ms[a]-ms['native']/.9))
        for f in (1,2):
            for b in range(1,5):
                old,new=by[f,b,'stock',band],by[f,b,'exact',band]
                pairs.append(dict(band=band,fork=f,block=b,stock_first=slots[f,b,'stock']<slots[f,b,'exact'],stock_ms=old,exact_ms=new,native_ms=by[f,b,'native',band],saved_ms=old-new,saving_percent=100*(old-new)/old,exact_native_share=by[f,b,'native',band]/new))
        v=[r for r in pairs if r['band']==band]
        ratios=[mean(w['exact_ms'] for w in v if w['fork']==f)/mean(w['stock_ms'] for w in v if w['fork']==f) for f in (1,2)]
        wins=sum(w['saved_ms']>0 for w in v);savings=[mean(w['saved_ms'] for w in v if w['fork']==f) for f in (1,2)]
        windows[band]=dict(stock_ms=ms['stock'],exact_ms=ms['exact'],native_ms=ms['native'],native_share=ms['native']/ms['exact'],wins=wins,mean_saved_ms=mean(w['saved_ms'] for w in v),median_saved_ms=median(w['saved_ms'] for w in v),fork_saved_ms=savings,pooled_ratio=ms['exact']/ms['stock'],fork_ratios=ratios,orders_saved_ms=[mean(w['saved_ms'] for w in v if w['stock_first']==v0) for v0 in [True,False]],blocks_ge_90=sum(w['exact_native_share']>=.9 for w in v))
    write(dst/'measurements.csv',measurements);write(dst/'pairs.csv',pairs)
    h=data['hashes'];acc=data['agreement'];assert len(h)==6*(steps+1) and len(acc)==4*(steps+1)
    fh=[x for x in h if not yes(x['historical_match'])];fr=[x for x in h if not yes(x['replicates'])];neq=[x for x in h if x['arm']=='exact' and x['sha256']!=x['stock_sha256']]
    num={}
    for a in ('stock','exact'):
        aa=[x for x in acc if x['arm']==a and x['fork']=='1'];allrows=[x for x in acc if x['arm']==a]
        bad=[dict(fork=int(x['fork']),position=int(x['position']),failed=x['failed_checks']) for x in allrows if x['verdict']!='PASS']
        num[a]=dict(native_passed=len(aa)-sum(x['verdict']!='PASS' for x in aa),positions=len(aa),full_failures=bad,top1=sum(int(x.get('top1_agrees') or 0) for x in aa),worst_kl=max(float(x.get('kl_ref_candidate_nats') or 0) for x in aa),worst_rms=max(float(x.get('rms_logits') or 0) for x in aa),worst_abs=max(float(x.get('max_abs_logits') or 0) for x in aa),mean_delta_next_nll=mean(float(x['delta_next_nll']) for x in aa if x.get('delta_next_nll')))
    numeric=not neq and not fr and not fh and not num['stock']['full_failures'] and not num['exact']['full_failures']
    close=[x for x in acc if x['fork']=='1' and x['arm']=='exact' and x.get('ref_top1_margin') and float(x['ref_top1_margin'])<=.1]
    if close:write(dst/'close-positions.csv',close)
    scope_gate=windows['129-512'] if steps==512 else windows['response'];basegate=scope_gate['wins']>=7 and min(scope_gate['fork_saved_ms'])>0
    controls=(windows['1-128']['pooled_ratio']<=1.01 and max(windows['1-128']['fork_ratios'])<=1.02) if steps==512 else True
    subgates={w:windows[w]['wins']>=6 and windows[w]['mean_saved_ms']>0 for w in ['129-256','257-384','385-512']} if steps==512 else {}
    speed=basegate and all(subgates.values()) and windows['response']['mean_saved_ms']>0
    receipt=dict(scope=scope,attempts=[str(p) for p in attempts],steps=steps,windows=windows,numerics=num,closest_margin=min(float(x['ref_top1_margin']) for x in acc if x.get('ref_top1_margin')),
        distinct_vectors=steps+1,captured=len(h),agreement_rows=len(acc),historical_vectors_compared=sum(bool(x['step19_sha256']) for x in h),historical_failures=fh,replication_failures=fr,exact_stock_failures=neq,
        numerical_pass=numeric,extension_or_seam_gate=basegate,per_new_window_gates=subgates,performance_pass=speed,unchanged_window_pass=controls,model_admission=bool(numeric and speed and controls),
        ledger_sha256={p.name:sha(p) for p in sorted(dst.glob('*.csv'))})
    dump(dst/'summary.json',receipt)
    print(scope,'whole response',windows['response'],'admission',receipt['model_admission'],flush=True)
