from campaign import OUT,ROOT,read
from pathlib import Path
jobs=sorted(((p,read(p)) for p in OUT.glob('*.json')),key=lambda v:v[1]['start'])
for p,j in jobs:
    if 'exit' not in j:
        log=p.with_suffix('.log').read_text(errors='replace').splitlines()
        print('Running',j['stage'],j['start'],log[-1][:240] if log else '')
    elif j['exit']!=0:
        rec=ROOT/'results/recovered'/(j['stage']+'.json')
        print('Earlier failure',j['stage'],('verified '+read(rec)['accepted_stage']) if rec.is_file() else 'recovery pending')
print('Completed',sum('end' in j for p,j in jobs),'of',len(jobs),'started')
