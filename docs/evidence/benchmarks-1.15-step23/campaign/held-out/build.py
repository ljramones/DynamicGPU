"""Prepare an independent paired probe before opening any first-round predictions."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

root=Path(__file__).resolve().parent
animals=['cat','dog','horse','fox']
stations=['Glass','Brick','Cobalt','Pearl','Granite','Slate','Ruby','Coral']
names=['Alice','James','Helen','Peter','Mary','Simon','John','Susan']
r=random.Random(392713)
cases=[]
def parse(case):
    habitats={}
    assignments={}
    for line in case['prompt'].splitlines():
        m=re.fullmatch(r'The (\w+) pavilion houses the (\w+)\.',line)
        if m:habitats[m[1]]=m[2]
        m=re.fullmatch(r'(\w+) is visiting the (\w+) pavilion\.',line)
        if m:assignments[m[1]]=m[2]
    last=case['prompt'].splitlines()[-1]
    v=re.fullmatch(r'In the (\w+) pavilion, visitors see the',last)
    station=v[1] if v else assignments[re.fullmatch(r'At the pavilion on (\w+)\'s ticket, the animal is the',last)[1]]
    return habitats[station]
for task in ('direct','two_hop'):
    for n in range(24):
        place=r.sample(stations,4);who=r.sample(names,4);idx=r.sample(range(4),4)
        order=r.sample(range(4),4);vis_order=r.sample(range(4),4)
        target=n%4;changed=(target+1+n//4%3)%4
        objects=animals[:];r.shuffle(objects)
        left=objects.index(animals[target]);right=objects.index(animals[changed])
        pair=f'museum-{task}-{n:02}'
        for side in 'ab':
            lookup=objects[:];vis=idx[:]
            if side=='b':
                if task=='direct':lookup[left],lookup[right]=lookup[right],lookup[left]
                else:
                    a,b=idx.index(left),idx.index(right);vis[a],vis[b]=vis[b],vis[a]
            habitats=[f'The {place[i]} pavilion houses the {lookup[i]}.' for i in order]
            assignments=[f'{who[i]} is visiting the {place[vis[i]]} pavilion.' for i in vis_order]
            # Counterbalance whether routes or animal facts are encountered first.
            facts=habitats if task=='direct' else (habitats+assignments if n%2 else assignments+habitats)
            cue=f'In the {place[left]} pavilion, visitors see the' if task=='direct' else f"At the pavilion on {who[idx.index(left)]}'s ticket, the animal is the"
            gold=animals[target if side=='a' else changed]
            row=dict(id=f'{pair}-{side}',pair=pair,task=task,prompt='\n'.join(facts)+'\n\n'+cue,gold=gold)
            assert parse(row)==gold
            cases.append(row)
for a,b in zip(cases[::2],cases[1::2]):
    assert a['pair']==b['pair'] and a['gold']!=b['gold'] and a['prompt'].splitlines()[-1]==b['prompt'].splitlines()[-1]
    assert Counter(a['prompt'].split())==Counter(b['prompt'].split())
for t in ('direct','two_hop'):
    assert Counter(v['gold'] for v in cases if v['task']==t)=={a:12 for a in animals}
path=root/'probe.jsonl'
path.write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases))
(root/'candidates.json').write_text(json.dumps(animals)+'\n')
(root/'freeze.json').write_text(json.dumps(dict(cases=len(cases),pairs=len(cases)//2,choices=animals,
    seed=392713,rule_reader_correct=len(cases),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2)+'\n')
