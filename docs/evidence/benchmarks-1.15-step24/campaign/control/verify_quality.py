"""Check every archived prediction against the fixtures and count source pairs, independent of component reporting."""
import csv
from collections import defaultdict,Counter
import hashlib
import json
from pathlib import Path
from math import isfinite

R=Path('/private/tmp/step24-quality')
C=Path('/private/tmp/step24')
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(i) for i in p.read_text().splitlines()]

def main():
    fixture={x['id']:x for p in (R/'loom-cue-order.jsonl',C/'prose/probe.jsonl') for x in rows(p)}
    assert len(fixture)==512
    joined={(x['model'],x['id']):x for x in rows(R/'joined.jsonl')}
    assert len(joined)==3*512
    out=[];robust=[];incorrect=[]
    for arm in ('loom','pythia','mhc'):
        d=Path(read(R/'results'/arm/'latest.json')['attempt'])
        raw=rows(d/'predictions.jsonl')
        assert len(raw)==len(fixture) and {x['id'] for x in raw}==fixture.keys()
        if arm=='loom':
            by_item={(fixture[x['id']]['source_id'],fixture[x['id']]['order'],fixture[x['id']]['cue']):x for x in raw}
            for x in raw:
                q=fixture[x['id']]
                if q['family']!='locker' or not q['step23_control'] or x['top_vocab_text'].strip().lower()!='incorrect':
                    continue
                alternate=by_item[q['source_id'],q['order'],'question']
                assert alternate['id']!=x['id']
                incorrect.append(dict(source_id=q['source_id'],source_pair=q['source_pair'],gold=q['gold'],cloze=x['answer'],
                    asserted_cloze=joined[arm,x['id']]['assertion'],question=alternate['answer'],asserted_question=joined[arm,alternate['id']]['assertion']))
            assert len(incorrect)==27
        pairs=defaultdict(list)
        for f in raw:
            i=f['id'];item=fixture[i];j=joined[arm,i]
            assert all(isfinite(v) for v in f['choice_logits'].values())
            assert f['top_id']==f['generated_ids'][0] and len(f['generated_ids'])<=8
            b=f['conditional_choice']==item['gold'];u=f['top_id']==f['choice_ids'][item['gold']]
            g=j['assertion']==item['gold']
            assert (b,u,g)==(j['best4'],j['unrestricted1'],j['generated'])
            pairs[item['family'],item['cue'],item['order'],item['source_pair']].append((b,u,g))
        bins=defaultdict(list);over=defaultdict(list)
        for (fam,cue,order,pair),v in pairs.items():
            assert len(v)==2
            correct=tuple(map(all,zip(*v)))
            bins[(fam,cue,order)].append(correct);over[(fam,pair)].append(correct)
        for (family,cue,order),v in bins.items():
            counts=list(map(sum,zip(*v)))
            out.append(dict(model=arm,family=family,cue=cue,order=order,pairs=len(v),best4=counts[0],first=counts[1],assertion=counts[2]))
        for family in sorted({f for f,_ in over}):
            counts=Counter();n=0
            for (f,_),v in over.items():
                if f!=family:continue
                n+=1
                assert len(v)==(4 if family in ('locker','museum') else 1)
                for m,val in zip(('best4','first','assertion'),map(all,zip(*v))):
                    counts[m]+=val
            robust.append(dict(model=arm,family=family,total=n,**counts))
    root=C/'audit';root.mkdir(exist_ok=True)
    for name,records in [('quality-cell-scores.csv',out),('quality-source-pairs.csv',robust),('loom-incorrect-followup.csv',incorrect)]:
        with (root/name).open('w',newline='') as f:
            w=csv.DictWriter(f,records[0].keys(),lineterminator='\n');w.writeheader();w.writerows(records)
    print('Validated 1,536 generations and original-unit complete-pair counts.')
if __name__=='__main__':main()
