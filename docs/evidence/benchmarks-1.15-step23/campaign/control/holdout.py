"""Apply the preregistered paired-screen principle and schedule a separately frozen replication."""
from pathlib import Path
import json
import time
from campaign import ROOT,submit

arch=Path('/private/tmp/step23-arch')
def latest(name):
    p=arch/'results/screen'/name/'latest.json'
    return json.loads(p.read_text())['summary']['scores']
def main():
    names=('pythia','loom','mhc','loop')
    while not all((arch/'results/screen'/m/'latest.json').exists() for m in names):time.sleep(2)
    scores={}
    for m in names: scores.update(latest(m))
    groups={'pythia_family':['pythia','loom','mhc'],'loop_budget':['loop2','loop4','loop8']}
    decision={}
    for group,arms in groups.items():
        # Screen for a directional difference among comparators on complete pairs.
        # Eight of 32 direct pairs is four times the random independent-pair expectation.
        direct=max(scores[m]['direct']['both_correct'] for m in arms)
        pairs=[scores[m]['two_hop']['both_correct'] for m in arms]
        decision[group]=dict(arms=arms,direct_best=direct,two_hop=pairs,replicate=direct>=8 and len(set(pairs))>1)
    selected=[]
    if decision['pythia_family']['replicate']: selected+=['pythia','loom','mhc']
    if decision['loop_budget']['replicate']:selected+=['loop']
    out=ROOT/'holdout-decision.json'
    if out.exists():raise RuntimeError('Holdout decision already made')
    out.write_text(json.dumps({'groups':decision,'selected':selected},indent=2)+'\n')
    for i,m in enumerate(selected):submit(f'{70+i:03}-held-{m}','architecture',[m,'held'])
    print(json.dumps(decision),flush=True)
if __name__=='__main__':main()
