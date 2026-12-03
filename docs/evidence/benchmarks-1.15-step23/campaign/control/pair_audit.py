"""Independently rescore forced choices, swaps and depth transitions from recorded logits."""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def audit(cases, files):
    truth={r['id']:r for r in cases}
    assert len(truth)==len(cases)
    pairs=defaultdict(list)
    for case in cases: pairs[(case['task'],case['pair'])].append(case)
    for a,b in pairs.values():
        assert a['gold']!=b['gold']
        if a['pair'].startswith('easy-direct-'):
            assert a['prompt'].endswith(' and') and b['prompt'].endswith(' and')
            assert Counter(re.findall(r'\w+',a['prompt']))==Counter(re.findall(r'\w+',b['prompt']))
        else:
            assert a['prompt'].rsplit('\n',1)[1]==b['prompt'].rsplit('\n',1)[1]
    metrics=[]; contrasts=[]; ledgers={}
    for tag,path in files.items():
        preds=read(path);table={row['id']:row for row in preds}
        assert len(table)==len(preds) and set(table)==set(truth)
        for row in preds:
            logits=row['candidate_logits']
            assert all(math.isfinite(v) for v in logits.values()) and row['choice']==max(logits,key=logits.get)
        by_task=defaultdict(list)
        for key,(a,b) in pairs.items():
            x,y=(table[item['id']] for item in (a,b))
            ca,cb=a['gold'],b['gold']
            delta=(x['candidate_logits'][ca]-x['candidate_logits'][cb]+y['candidate_logits'][cb]-y['candidate_logits'][ca])/2
            tied_x={label for label,v in x['candidate_logits'].items() if v==max(x['candidate_logits'].values())}
            tied_y={label for label,v in y['candidate_logits'].items() if v==max(y['candidate_logits'].values())}
            by_task[key[0]].append((int(x['choice']==ca)+int(y['choice']==cb),delta,
                                    tied_x=={ca} and tied_y=={cb},ca in tied_x and cb in tied_y))
        ledgers[tag]=table
        for name,values in by_task.items():
            scores,d,lower,upper=zip(*values)
            metrics.append(dict(model=tag,task=name,items_correct=sum(scores),items=len(scores)*2,pairs_passed=scores.count(2),
                                pairs=len(scores),pairs_under_all_tie_orders=sum(lower),pairs_possible_with_ties=sum(upper),
                                direction_correct=sum(v>0 for v in d),zero=sum(v==0 for v in d),median_signed_contrast=median(d)))
    for i,(left,lhs) in enumerate(ledgers.items()):
        for right,rhs in list(ledgers.items())[i+1:]:
            for task in sorted({k[0] for k in pairs}):
                count=Counter()
                for (name,_),cs in pairs.items():
                    if name!=task: continue
                    lf=[lhs[c['id']]['choice']==c['gold'] for c in cs]
                    rt=[rhs[c['id']]['choice']==c['gold'] for c in cs]
                    count['pairs_corrected']+=not all(lf) and all(rt)
                    count['pairs_spoiled']+=all(lf) and not all(rt)
                    count['items_corrected']+=sum(not a and b for a,b in zip(lf,rt))
                    count['items_spoiled']+=sum(a and not b for a,b in zip(lf,rt))
                contrasts.append(dict(first=left,second=right,task=task,**count))
    return metrics,contrasts

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fixture');p.add_argument('outdir',type=Path);p.add_argument('models',nargs='+')
    args=p.parse_args();out=args.outdir;out.mkdir(parents=True,exist_ok=True)
    metrics,contrasts=audit(read(args.fixture),dict(s.split('=',1) for s in args.models))
    for name,data in [('scores.csv',metrics),('contrasts.csv',contrasts)]:
        if data:
            with (out/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
