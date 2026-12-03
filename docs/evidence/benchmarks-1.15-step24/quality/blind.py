"""Prepare an anonymous stack of unresolved answer fragments before opening checkpoint summaries."""
from collections import defaultdict
from common import ROOT,ARMS,read,write,lines,jlines,sha,cases
from sentences import parse
import hashlib,json,re

def key(row,case):
    # Distinguish snippets explicitly naming a prompt entity according to whether it is the requested one.
    from referents import entities
    mentioned,requested,bridge=entities(row,case)
    labels=' '.join(sorted(case['choices']));text=row['answer'].strip()
    j=json.dumps([labels,text,sorted(mentioned),requested,bridge],ensure_ascii=True)
    return hashlib.sha256(('step24-anon-137\n'+j).encode()).hexdigest()[:16],dict(choices=labels,fragment=text,mentioned=sorted(mentioned),requested_among_mentioned=requested,bridge_among_mentioned=bridge)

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
