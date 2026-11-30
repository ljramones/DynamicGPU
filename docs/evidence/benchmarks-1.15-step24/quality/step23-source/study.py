"""Frozen-input definitions and standard-library scoring utilities."""
from collections import Counter, defaultdict
from pathlib import Path
import csv, hashlib, json, re
from download import MODELS
ROOT=Path(__file__).resolve().parent
PACK=ROOT/'packet'; HELD=Path('/private/tmp/step23/held-out')
FIXTURES={'screen':(PACK/'probe.jsonl',('red','blue','green','black'),'46e2a7bb60f108a8d500ace03742b7d102e92db7713caf5b5f83a0fee0bfbb96'),
          'held':(HELD/'probe.jsonl',('cat','dog','horse','fox'),'85b128e168366cd463b74058dc0a13766717991d2443b57476e988b152e815bf')}
FIXTURES['graded']=(Path('/private/tmp/step23/graded/probe.jsonl'),FIXTURES['screen'][1],'8d10b1065826de8c75dfd42809dbf39cd1ba7aed2784be92bb04f0d3f5eb5707')
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.new');t.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');t.replace(p)
def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s]
def cases(scope):
    path,choices,h=FIXTURES[scope]
    assert digest(path)==h
    a=lines(path)
    assert len({r['id'] for r in a})==len(a)
    groups=defaultdict(list)
    for r in a:
        assert r['gold'] in choices
        groups[r['pair']].append(r)
    for g in groups.values():
        assert len(g)==2 and g[0]['gold']!=g[1]['gold'] and g[0]['task']==g[1]['task']
        if scope!='graded':assert g[0]['prompt'].splitlines()[-1]==g[1]['prompt'].splitlines()[-1]
        assert Counter(re.findall(r'\w+',g[0]['prompt']))==Counter(re.findall(r'\w+',g[1]['prompt']))
    assert len(a)=={'screen':128,'held':96,'graded':64}[scope]
    return a
def predictions(rows,scope):
    c=cases(scope);choices=FIXTURES[scope][1];items={r['id']:r for r in rows}
    assert len(rows)==len(items)==len(c)
    out={}
    for a in c:
        r=items[a['id']];scores=r['candidate_logits'];idx=max(range(len(choices)),key=lambda i:scores[choices[i]])
        assert r['choice']==choices[idx] and r['gold']==a['gold']
        out[a['id']]=r['choice']==r['gold']
    return out
def summary(rows,scope):
    values=predictions(rows,scope);a=cases(scope);by_id={r['id']:r for r in rows}
    out={}
    for task in ('direct','two_hop'):
        rr=[c for c in a if c['task']==task];pairs=defaultdict(list)
        for r in rr:pairs[r['pair']].append(values[r['id']])
        out[task]={'items':len(rr),'correct':sum(values[r['id']] for r in rr),'pairs':len(pairs),
                   'both_correct':sum(all(g) for g in pairs.values()),'tied_max':sum(by_id[r['id']]['ties']>1 for r in rr),
                   'unrestricted_gold':sum(by_id[r['id']]['top_vocab_id']==by_id[r['id']]['candidate_ids'][r['gold']] for r in rr)}
    return out
def verify_fixture():
    rr=cases('screen')
    from sys import path
    path.insert(0,str(PACK))
    from probe import make_cases,score
    assert rr==make_cases()
    oracle=[]
    for r in rr:
        colors=dict(re.findall(r'Locker (\w+) has a (\w+) seal\.',r['prompt']))
        parcel=dict(re.findall(r'Parcel (\w+) goes to locker (\w+)\.',r['prompt']))
        question=r['prompt'].splitlines()[-1]
        location=question.split()[-2] if r['task']=='direct' else parcel[question.split()[-2]]
        oracle.append({'id':r['id'],'choice':colors[location]})
    checks={'oracle':score(rr,oracle),'constant_red':score(rr,[{'id':r['id'],'choice':'red'} for r in rr])}
    assert sum(v['both_correct'] for v in checks['oracle'].values())==64 and sum(v['correct'] for v in checks['constant_red'].values())==32
    assert sum(v['both_correct'] for v in checks['constant_red'].values())==0
    checks.update(packet={p.name:digest(p) for p in PACK.glob('*') if p.is_file()},archive_sha256=digest('/Users/larrymitchell/Downloads/NNJava-Seven-Paper-First-Experiments.zip'))
    write(ROOT/'meta/fixture.json',checks)
if __name__=='__main__':verify_fixture()
