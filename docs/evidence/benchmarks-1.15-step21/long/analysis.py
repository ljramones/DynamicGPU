from collections import defaultdict
from itertools import combinations,product
from statistics import mean,median
from common import *
def analyze(scope,attempts):
    dst=ROOT/'results'/scope
    vals={};checks=[];all_rows=[];maps_checked=[];sched=read(ROOT/'schedule.json')[scope]
    for fork,d in enumerate(attempts,1):
        masked=rows(d/'timing.csv');ts=rows(d/'tokens.csv')
        assert len(masked)==16 and len(ts)==16*512
        by=defaultdict(list)
        for t in ts:by[t['ticket']].append(t)
        for b,s in zip(masked,sched[str(fork)]):
            assert b['ticket']==s['ticket'] and int(b['block'])==s['block'] and int(b['slot'])==s['slot']
            t=by[b['ticket']];ns=[int(x['wall_ns']) for x in t]
            assert [int(x['visible_keys']) for x in t]==list(range(DEPTH+1,DEPTH+STEPS+1))
            total=int(b['total_ns']);assert .98<=sum(ns)/total<=1
            bands=ms_windows(total,ns);key=(fork,s['block'],s['kind'],s['arm'])
            assert key not in vals;vals[key]=bands
            all_rows.append({**b,**{k:s[k] for k in ('kind','arm','mode')},**bands})
        hs=rows(d/'hashes.csv');assert len(hs)==2*(STEPS+1)
        checks+=hs;maps_checked.append(read(d/'map-check.json'))
    write(dst/'measurements.csv',all_rows)
    all_pairs=[];windows={};shams={};effects={}
    for band in WINDOWS:
        pp=[]
        for f in (1,2):
            for b in range(1,5):
                x={k:[vals[f,b,k,arm][band] for arm in ('A','B')] for k in ('real','sham')}
                rs,xs=[x[k][0]-x[k][1] for k in ('real','sham')]
                active=next(s for s in sched[str(f)] if s['block']==b and s['kind']=='real')
                pp.append(dict(window=band,fork=f,block=b,real_first=active['pair_slot']==1,a_first=active['arm']=='A',stock_ms=x['real'][0],exact_ms=x['real'][1],sham_A_ms=x['sham'][0],sham_B_ms=x['sham'][1],saved_ms=rs,sham_saved_ms=xs,net_ms=rs-xs))
        all_pairs+=pp
        stock,exact=[mean(p[k] for p in pp) for k in ('stock_ms','exact_ms')]
        def fork_means(k):return [mean(p[k] for p in pp if p['fork']==f) for f in (1,2)]
        windows[band]=dict(stock_ms=stock,exact_ms=exact,stock_tps=1000/stock,exact_tps=1000/exact,mean_saved_ms=mean(p['saved_ms'] for p in pp),median_saved_ms=median(p['saved_ms'] for p in pp),fork_saved_ms=fork_means('saved_ms'),wins=sum(p['saved_ms']>0 for p in pp),pooled_ratio=exact/stock,fork_ratios=[e/s for e,s in zip(fork_means('exact_ms'),fork_means('stock_ms'))],order_saved_ms=[mean(p['saved_ms'] for p in pp if p['a_first']==which) for which in (True,False)])
        perm=[]
        choices=list(combinations(range(1,5),2))
        for orders in product(choices,repeat=2):
            perm.append(mean(p['net_ms']*(1 if ((p['block'] in orders[p['fork']-1])==p['real_first']) else -1) for p in pp))
        shams[band]=dict(signed_mean_ms=mean(p['sham_saved_ms'] for p in pp),median_abs_ms=median(abs(p['sham_saved_ms']) for p in pp),max_abs_ms=max(abs(p['sham_saved_ms']) for p in pp),fork_means_ms=fork_means('sham_saved_ms'))
        net=mean(p['net_ms'] for p in pp)
        effects[band]=dict(net_mean_ms=net,net_fork_ms=fork_means('net_ms'),net_wins=sum(p['net_ms']>0 for p in pp),randomization_p=sum(v>=net-1e-12 for v in perm)/len(perm),assignments=len(perm))
    write(dst/'pairs.csv',all_pairs)
    first=windows['1-128'];tail=windows['129-512']
    gates=dict(tail_wins=tail['wins']>=7,positive_both=min(tail['fork_saved_ms'])>0,whole_mean=windows['response']['mean_saved_ms']>0,
               unchanged_first=first['pooled_ratio']<=1.01 and max(first['fork_ratios'])<=1.02)
    gates.update({w:windows[w]['wins']>=6 and windows[w]['mean_saved_ms']>0 for w in ('129-256','257-384','385-512')})
    gate=all(gates.values());numeric=all(x['identical']=='True' for x in checks);mapped=all(x['matched'] for x in maps_checked)
    info=dict(scope=scope,attempts=list(map(str,attempts)),windows=windows,sham=shams,real_minus_sham=effects,gates=gates,performance_pass=gate,numerical_pass=numeric,identical=sum(x['identical']=='True' for x in checks),checked=len(checks),matched_pages=mapped,map_checks=maps_checked,model_admission=gate and numeric and mapped,ledgers={n:sha(dst/n) for n in ('pairs.csv','measurements.csv')})
    save(dst/'summary.json',info);return info
