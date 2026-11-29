"""Audit observed public choices, 12 paired wall samples and the fastest eligible GPU median."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

KEY = 'm n k layout batch input output epilogue'.split()

def key(row):
    return tuple(row[k] for k in KEY)

def read(file):
    with file.open(newline='') as f:
        return list(csv.DictReader(f))

def records(stage):
    cases=read(stage/'cases.csv')
    raw=defaultdict(lambda:defaultdict(dict))
    with gzip.open(stage/'raw.csv.gz','rt',newline='') as f:
        for row in csv.DictReader(f):
            slot=raw[key(row)][row['arm']]
            i=int(row['round'])
            assert i not in slot
            slot[i]=float(row['wall_us'])
    assert {key(x) for x in cases}==set(raw)
    return cases,raw

def paired(raw,arm,control):
    assert set(raw[arm])==set(raw[control])==set(range(12))
    ratio=[raw[arm][i]/raw[control][i] for i in range(12)]
    return dict(wall_ratio=median(ratio),wins=sum(x<1 for x in ratio))

def write(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0],lineterminator='\n');writer.writeheader();writer.writerows(rows)

def analyze(runs,phase,dataset,priors,baseline_runs=None):
    baseline_runs=baseline_runs or runs
    acc=[]
    for backend in ['metal','vulkan']:
        for kind in ['dense','q6k']:
            name=f'{backend}-{kind}'
            dest=runs/phase/name
            if not (dest/'receipt.json').exists():continue
            rc=json.loads((dest/'receipt.json').read_text())
            assert rc['exit_code']==0 and rc['status']=='completed'
            cases,raw=records(dest)
            source={'discovery':'discovery','recheck':'discovery','holdout':'stockholdout','stockholdout':'stockholdout','regression':None,'extra':'extra','reextra':'extra','stockreserve':'stockreserve','reserve':'stockreserve'}[dataset]
            if source is not None:
                prior={key(r):r['picked'] for r in read(baseline_runs/source/name/'cases.csv')}
            else:
                prior={k:r['selected'] for (b,t,k),r in priors.items() if b==backend and t==kind}
            for row in cases:
                k=key(row); old=prior[k];pick=row['picked']; arms=raw[k]
                minimum=min(float(j) for a,j in json.loads(row['gpu_us_by_arm']).items() if a!='AUTO' and not (row['input']=='FP32' and a=='SIMDGROUP_MATRIX'))
                regret=float(row['auto_gpu_us'])/minimum
                assert abs(regret-float(row['regret']))<1e-6
                a=paired(arms,'AUTO',old)
                previous=priors.get((backend,kind,k))
                record=dict(phase=phase,backend=backend,kind=kind,section=row['section'],**dict(zip(KEY,k)),old=old,picked=pick,fastest=row['fastest_gpu'],
                    regret=regret,gate=row['gate'],old_forced_gpu_us=json.loads(row['gpu_us_by_arm'])[old],auto_gpu_us=row['auto_gpu_us'],
                    old_forced_wall_us=json.loads(row['wall_us_by_arm'])[old],auto_wall_us=json.loads(row['wall_us_by_arm'])['AUTO'],
                    **a,changed=old!=pick,qualified=a['wall_ratio']<=.95 and a['wins']>=10,
                    would_skinny_vs_old=paired(arms,'SKINNY',old)['wall_ratio'],would_skinny_wins=paired(arms,'SKINNY',old)['wins'],
                    prev_step12_changed=False,legacy='',legacy_ratio='',legacy_wins='')
                if previous:
                    record['legacy']=previous['previous']
                    record['prev_step12_changed']=previous['previous']!=previous['selected']
                    v=paired(arms,'AUTO',previous['previous']);record['legacy_ratio']=v['wall_ratio'];record['legacy_wins']=v['wins']
                acc.append(record)
    return acc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',type=Path)
    p.add_argument('phase')
    p.add_argument('dataset',choices=['discovery','holdout','stockholdout','regression','recheck','extra','reextra','reserve','stockreserve'])
    p.add_argument('out',type=Path)
    p.add_argument('--baseline-runs',type=Path)
    p.add_argument('--prior',type=Path,default=Path(__file__).resolve().parent.parent/'benchmarks-1.15-step12/selectors/results/product-vs-projection.csv')
    args=p.parse_args()
    priors={(r['backend'],r['kind'],key(r)):r for r in read(args.prior)}
    results=analyze(args.runs,args.phase,args.dataset,priors,args.baseline_runs)
    write(args.out,results)
    groups=defaultdict(list)
    for r in results:groups[(r['backend'],r['kind'])].append(r)
    for (b,k),v in groups.items():
        changed=[r for r in v if r['changed']]; print(b,k,'over',sum(r['gate']!='PASS' for r in v),'of',len(v),'max',round(max(r['regret'] for r in v),3),'changed',len(changed),'qualified',sum(r['qualified'] for r in changed))
