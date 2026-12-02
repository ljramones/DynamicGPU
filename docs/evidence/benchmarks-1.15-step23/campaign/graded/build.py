"""Freeze a difficulty calibration after the three all-red LoopFormer screen results."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
root=Path(__file__).resolve().parent
colors=['red','blue','green','black']
rng=random.Random(230108)
rows=[]
for task in ('direct','two_hop'):
    for n in range(16):
        group=n//4
        a=colors[n%4];b=colors[(n%4+[1,2,3,1][group])%4]
        first,second=rng.sample(['door','boat','hat','coat','van','car','roof','wall','box','bag'],2)
        queried=first if n%2 else second
        pair=f'easy-{task}-{n:02}'
        for side,gold,foil in [('a',a,b),('b',b,a)]:
            if task=='direct':
                # The two colors occur equally often. Only which pattern is still in progress changes.
                words=3+group
                p=' and '.join([foil]*words)+'\n'+' and '.join([gold]*words)+' and'
                assert re.search(r'(\w+) and$',p).group(1)==gold
            else:
                assigned={queried:gold,(second if queried==first else first):foil}
                p=f'The {first} is {assigned[first]}. The {second} is {assigned[second]}.\nThe {queried} is'
                tmp=dict(re.findall(r'The (\w+) is (\w+)\.',p));assert tmp[queried]==gold
            rows.append(dict(task=task,id=pair+'-'+side,pair=pair,prompt=p,gold=gold))
for a,b in zip(rows[::2],rows[1::2]):
    assert Counter(re.findall(r'\w+',a['prompt']))==Counter(re.findall(r'\w+',b['prompt']))
    assert a['gold']!=b['gold']
for t in ('direct','two_hop'):
    assert Counter(row['gold'] for row in rows if row['task']==t)=={c:8 for c in colors}
f=root/'probe.jsonl';f.write_text(''.join(json.dumps(row)+'\n' for row in rows))
(root/'candidates.json').write_text(json.dumps(colors)+'\n')
(root/'freeze.json').write_text(json.dumps(dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),cases=64,pairs=32,
    rule_reader=64,labels={'direct':'immediate color repetition','two_hop':'literal two-object binding (one hop)'},
    trigger='All three original LoopFormer budgets predicted red on every original item',
    interpretation='Diagnostic measuring easier completion and one-binding behavior; never counts as original or held-out two-hop accuracy.'),indent=2)+'\n')
