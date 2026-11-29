"""Report the predeclared Step 13 change families and every miss directly from completed phase receipts."""
import argparse
import csv
import importlib.util
from collections import defaultdict
from pathlib import Path
from statistics import median

K = 'm n k layout batch input output epilogue'.split()
def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))
def save(path, items):
    if items:
        with path.open('w', newline='') as stream:
            out=csv.DictWriter(stream,fieldnames=items[0],lineterminator='\n');out.writeheader();out.writerows(items)
def family(row):
    if row['kind']=='q6k': return '-'.join((row['backend'],'q6k',row['input'],row['m']))
    return '-'.join((row['backend'],'four' if row['batch']=='4' else 'five'))
def ident(row): return (row['backend'],row['kind'],*(row[k] for k in K))

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('out', type=Path)
p.add_argument('--repo', type=Path,required=True)
p.add_argument('--baseline',type=Path,required=True)
p.add_argument('--runs', type=Path,required=True)
p.add_argument('phases',nargs='+')
args=p.parse_args()
spec=importlib.util.spec_from_file_location('selector_scoring',args.repo/'docs/evidence/benchmarks-1.15-step13-selectors/analyze.py')
score=importlib.util.module_from_spec(spec);spec.loader.exec_module(score)
prior_path=args.repo/'docs/evidence/benchmarks-1.15-step12/selectors/results/product-vs-projection.csv'
priors=rows(prior_path)
prior_map={(r['backend'],r['kind'],score.key(r)):r for r in priors}
allcases=[]
for phase in args.phases:
    case_list=score.analyze(args.runs,phase,phase,prior_map,args.baseline)
    allcases.extend(case_list)
args.out.mkdir(exist_ok=True,parents=True)
save(args.out/'per-case.csv',allcases)
save(args.out/'gate-misses.csv',[r for r in allcases if r['gate']!='PASS'])
save(args.out/'failed-changes.csv',[r for r in allcases if r['changed'] and not r['qualified']])
groups=defaultdict(list); conditions=defaultdict(list)
for r in allcases:
    conditions[(r['phase'],r['backend'],r['kind'])].append(r)
    if r['changed']:groups[family(r)].append(r)
family_rows=[]
for name,values in sorted(groups.items()):
    weak=[r for r in values if not r['qualified']]
    ratios=[float(r['wall_ratio']) for r in values]
    saved=[float(r['old_forced_wall_us'])-float(r['auto_wall_us']) for r in values]
    family_rows.append(dict(family=name,changed_observations=len(values),qualified=len(values)-len(weak),
                            failing=len(weak),median_paired_ratio=median(ratios),
                            max_paired_ratio=max(ratios),min_wins=min(r['wins'] for r in values),
                            median_saving_us=median(saved)))
save(args.out/'family-decisions.csv',family_rows)
condition_rows=[]
for (phase,api,kind),values in conditions.items():
    changed=[r for r in values if r['changed']]
    condition_rows.append(dict(phase=phase,backend=api,kind=kind,n=len(values),misses=sum(r['gate']!='PASS' for r in values),max_regret=max(r['regret'] for r in values),new_changes=len(changed),qualified=sum(r['qualified'] for r in changed)))
save(args.out/'phase-summary.csv',condition_rows)
historical={ident(r):r for r in priors}
legacy=[];prior_misses=[]
for r in allcases:
    if r['phase']!='regression':continue
    previous=historical[ident(r)]
    if previous['previous']!=previous['selected']:
        legacy.append(dict(backend=r['backend'],kind=r['kind'],**{k:r[k] for k in K},before=previous['previous'],old=previous['selected'],selected=r['picked'],same_pick=(previous['selected']==r['picked']),old_ratio=previous['paired_wall_ratio'],current_ratio=r['legacy_ratio'],wins=r['legacy_wins'],qualified=r['legacy_ratio']<=.95 and r['legacy_wins']>=10))
    if previous['gpu_gate']=='MISS':
        prior_misses.append(dict(backend=r['backend'],kind=r['kind'],**{k:r[k] for k in K},stock=previous['selected'],old_regret=previous['regret'],selected=r['picked'],regret=r['regret'],gate=r['gate'],old_forced_wall_us=r['old_forced_wall_us'],new_auto_wall_us=r['auto_wall_us'],paired_wall_ratio=r['wall_ratio'],wins=r['wins']))
save(args.out/'historical-44.csv',legacy);save(args.out/'historical-eight.csv',prior_misses)
for r in condition_rows:print(r['phase'],r['backend'],r['kind'],r['n'],r['misses'],round(r['max_regret'],3),r['new_changes'],r['qualified'])
for r in family_rows:
    if r['failing']:print('family-failure',r)
if legacy:print('retained',sum(x['same_pick'] for x in legacy),'of',len(legacy),'qualified',sum(x['qualified'] for x in legacy))
