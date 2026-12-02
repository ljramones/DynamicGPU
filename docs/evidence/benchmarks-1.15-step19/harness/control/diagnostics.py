"""Recompute hardware diagnostic tables from Step 19's recorded checks and intervals."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median,mean

def load(path): return json.loads(path.read_text())
def rows(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))
def table(head, data):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|',*['| '+' | '.join(map(str,row))+' |' for row in data]])
def collect(root):
    isolated=root/'results/isolated'
    cells=defaultdict(list)
    checks=defaultdict(list)
    for fork in (1,2):
        run=Path(load(isolated/f'seed-{fork}/complete.json')['attempt'])
        by_key=defaultdict(dict)
        for rec in rows(run/'timings.csv'):
            key=(rec['layout'],int(rec['depth']),int(rec['round']))
            by_key[key][int(rec['arm'])]=int(rec['gpu_ns'])
        assert len(by_key)==24
        for (layout,depth,roundno),vals in by_key.items():
            assert set(vals)=={0,1,2}
            for a in [1,2]:
                cells[layout,depth,a].append(vals[a]/vals[0])
        for rec in rows(run/'checks.csv'):
            position=int(rec['keys']); depth=32768 if position>=32768 else 4096
            checks[depth,rec['layout'],int(rec['arm'])].append((int(rec['changed_half_values']),int(rec['values']),float(rec['max_absolute_cpu_error'])))
    results=[]
    for d in [4096,32768]:
        for layout in ['linear','fragmented']:
            for a in [1,2]:
                xs=cells[layout,d,a]; vals=checks[d,layout,a]
                assert len(xs)==12 and len(vals)==258
                results.append(dict(depth=d,layout=layout,arm=['stock','exact','wide'][a],gpu_ratio=median(xs),wins=sum(x<1 for x in xs),outputs=sum(v[1] for v in vals),changed=sum(v[0] for v in vals),max_error=max(v[2] for v in vals)))
    return results
def section(root):
    data=collect(root)
    out=['## Isolated attention and replay','Two seeds exercised every visible length from 4,096 through 4,224 and 32,768 through 32,896 on consecutive and fragmented physical pages. The first length in each interval is a diagnostic boundary. A CPU reference accumulated dot products exactly and normalized in FP64. Every FP16 output was checked against half its local FP16 spacing plus 0.000003 absolute error. The timings pair the same seed, layout and round across the six possible route orders. A ratio below one is faster.','',table(['Occupied prefix','Page map','Variant','Median GPU time / stock','Paired wins','Changed FP16 outputs / checked'],[(r['depth'],r['layout'],r['arm'],f"{r['gpu_ratio']:.3f}",f"{r['wins']}/12",f"{r['changed']:,} / {r['outputs']:,}") for r in data]),'','The replay test changed the original recorded dispatch parameters in six ways. Its FP32 partials matched a fresh stock dispatch byte for byte. The selector guard also checks the actual bound parameters inside the new shader. The first prototype lacked that check and was replaced before timing.','', '## Attention time in the complete graph','The native Metal trace sampled four rotating layers per token and both attention stages in each sampled layer. Each trace sampled all 32 layers. The measurements below estimate each stage across the complete model. Ordinary responses bracketed every trace, and each profiled call checked its full output hash.','']
    cases=[('stock',4096,'4K stock'),('stock',32768,'32K stock, initial'),('exact',32768,'32K exact 256'),('wide',32768,'32K wide 512'),('stock',32768,'32K stock, repeat')]
    tbl=[]
    for arm,d,name in cases:
        label=f'trace-{arm}-{d}'+('-repeat' if 'repeat' in name else '')
        path=root/'results'/label/'summary.json'
        s=load(path);v=s['roles'];br=s['bracket_ratios']
        tbl.append([name,f"{v['attention.decode']:.3f}",f"{v['attention.combine']:.3f}",' / '.join(f'{x:.3f}' for x in br),s['hash_checks'],'Pass' if s['brackets_pass'] else 'Outside range'])
    out.extend([table(['Workload','Main attention ms/token','Combine ms/token','Profiled / ordinary wall time','Checked calls','Bracket'],tbl),'','The baseline trace at 32K overlapped CPU shader compilation. The independent stock repeat ran after the model and candidate traces. Hardware jobs held the same exclusive lock. Complete-response wall times determine promotion.',''])
    return '\n\n'.join([x for x in out if x!=''])+'\n'
if __name__=='__main__':
    r=Path(__file__).resolve().parents[1]
    print(section(r))
