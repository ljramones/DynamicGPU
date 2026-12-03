"""Shared evidence IO and source fixture verification."""
import hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OLD=Path('/private/tmp/step23-arch')
PROSE=Path('/private/tmp/step24/prose/probe.jsonl')
ARMS=('loom','pythia','mhc')
def read(path):return json.loads(Path(path).read_text())
def lines(path):return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
def write(path,x):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.writing')
    t.write_text(json.dumps(x,indent=2,ensure_ascii=True,allow_nan=False)+'\n');t.replace(p)
def jlines(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(json.dumps(v,ensure_ascii=True,allow_nan=False)+'\n' for v in x))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def known(model):
    ret={}
    for family,scope in [('locker','screen'),('museum','held')]:
        d=Path(read(OLD/'results'/scope/model/'latest.json')['attempt'])
        ret.update({(family,r['id']):r for r in lines(d/(model+'.jsonl')) if r['task']=='two_hop'})
    assert len(ret)==112
    return ret
def cases():
    a=lines(ROOT/'loom-cue-order.jsonl')
    sources=lines(OLD/'packet/probe.jsonl')+lines(Path('/private/tmp/step23/held-out/probe.jsonl'))
    orig={r['id']:r for r in sources if r['task']=='two_hop'}
    assert len(a)==448 and len(orig)==112
    assert set(Counter(r['source_id'] for r in a).values())=={4}
    for r in a:
        text=r['prompt'];src=orig[r['source_id']]
        if r['family']=='locker':
            v=dict(re.findall(r'Locker (\w+) has a (\w+) seal',text))
            b=dict(re.findall(r'Parcel (\w+) goes to locker (\w+)',text))
            query=re.search(r'(?:for parcel) (\w+)',text.split('\n\n')[-1]).group(1)
        else:
            v=dict(re.findall(r'The (\w+) pavilion houses the (\w+)',text))
            b=dict(re.findall(r'(\w+) is visiting the (\w+) pavilion',text))
            query=re.search(r"(\w+)'s ticket",text.split('\n\n')[-1]).group(1)
        assert v[b[query]]==r['gold']==src['gold']
        assert r['step23_control']==(r['prompt']==src['prompt'])
    assert len({r['source_id'] for r in a if r['step23_control']})==112
    b=lines(PROSE)
    for r in b:
        assert r['id'] and r['pair'] and r['family'] and 'step23_control' in r and not r['step23_control']
        assert r['gold'] in r['choices'] and len(r['choices'])==len(set(r['choices']))==4
    rr=a+b;groups=defaultdict(list)
    for r in rr:groups[r['pair']].append(r)
    assert len({r['id'] for r in rr})==len(rr)
    assert all(len(v)==2 and v[0]['gold']!=v[1]['gold'] for v in groups.values())
    return rr
