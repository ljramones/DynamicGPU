"""Prepare an anonymous stack of unresolved answer fragments before opening checkpoint summaries."""
from collections import defaultdict
from common import ROOT,ARMS,read,write,lines,jlines,sha,cases
from answers import parse,tidy
import hashlib,json,re

def key(row,case):
    # Distinguish snippets explicitly naming a prompt entity according to whether it is the requested one.
    cue=case['prompt'].split('\n\n')[-1];cue=cue.replace('Question:','').replace('Answer:','')
    names=set(re.findall(r'\b[A-Z][a-z]+\b',case['prompt'].split('\n\n')[0]))
    names-={'The','At','Locker','Parcel','Museum','When','In','There','A','Every'}
    mentioned={n for n in names if re.search(r'\b'+re.escape(n)+r'\b',row['answer'],re.I)}
    requested=sorted(n for n in mentioned if re.search(r'\b'+re.escape(n)+r'\b',cue,re.I))
    labels=' '.join(sorted(case['choices']));text=row['answer'].strip()
    j=json.dumps([labels,text,sorted(mentioned),requested],ensure_ascii=True)
    return hashlib.sha256(('step24-anon-137\n'+j).encode()).hexdigest()[:16],dict(choices=labels,fragment=text,mentioned=sorted(mentioned),requested_among_mentioned=requested)

def main():
    cs={r['id']:r for r in cases()};anon={}; terms=defaultdict(int)
    for arm in ARMS:
        d=read(ROOT/'results'/arm/'latest.json')
        for r in lines(__import__('pathlib').Path(d['attempt'])/'predictions.jsonl'):
            case=cs[r['id']];answer,status,method=parse(r['answer'],case['choices'])
            if method=='blind':
                h,v=key(r,case)
                if h in anon:assert anon[h]==v
                anon[h]=v;terms[h]+=1
    values=[dict(ref=h,**anon[h],occurrences=terms[h]) for h in sorted(anon)]
    jlines(ROOT/'blind-fragments.jsonl',values)
    write(ROOT/'blind-receipt.json',dict(count=len(values),occurrences=sum(terms.values()),sha256=sha(ROOT/'blind-fragments.jsonl')))
    print(len(values),sum(terms.values()))
if __name__=='__main__':main()
