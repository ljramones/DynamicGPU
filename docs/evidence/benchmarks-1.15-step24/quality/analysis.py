"""Score generation assertions and strictly pair all four repeated measures by their source."""
import argparse,csv,hashlib,json,itertools,math,statistics
from pathlib import Path
from collections import defaultdict,Counter
from sentences import parse
from blind import key
from common import ARMS,ROOT,read,write,jlines,lines,sha,cases

def csvfile(n,rows):
    if not rows:return
    with (ROOT/n).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def paired(v):return sum(all(pair) for pair in v)
def pvalue(corrected,spoiled):
    n=corrected+spoiled
    return min(1.0,2*sum(math.comb(n,j) for j in range(min(corrected,spoiled)+1))/2**n) if n else 1
def main():
    decisions=read(ROOT/'blind-decisions.json')
    assert decisions['input']==sha(ROOT/'blind-fragments.jsonl')
    judged={r['ref']:r['label'] for r in decisions['labels']}
    assert len(judged)==len(decisions['labels'])==len(lines(ROOT/'blind-fragments.jsonl'))
    cases_by={r['id']:r for r in cases()}; joined=[]; scores=[]; gr=defaultdict(list)
    methods=('best4','unrestricted1','generated')
    for arm in ARMS:
        receipt=read(ROOT/'results'/arm/'latest.json');d=Path(receipt['attempt']);assert receipt['summary']['predictions_sha256']==sha(d/'predictions.jsonl')
        ll=lines(d/'predictions.jsonl')
        assert len(ll)==len(cases_by) and {x['id'] for x in ll}==set(cases_by)
        for row in ll:
            case=cases_by[row['id']]
            answer,cl,rt=parse(row['answer'],case['choices'])
            if rt=='blind':
                h,_=key(row,case);answer=judged[h];cl='asserted' if answer else 'unresolved'
            assert answer=='' or answer in case['choices']
            score=dict(best4=row['conditional_choice']==case['gold'],unrestricted1=row['top_id']==row['choice_ids'][case['gold']],generated=answer==case['gold'])
            joined.append(dict(model=arm,id=row['id'],family=case['family'],source_pair=case['source_pair'],order=case['order'],cue=case['cue'],gold=case['gold'],assertion=answer,status=cl,method=rt,**score))
            gr[arm,case['family'],case['order'],case['cue'],case['source_pair']].append(score)
    keys=defaultdict(dict)
    for (arm,fam,o,c,p),pair in gr.items():
        assert len(pair)==2
        keys[arm,fam,o,c][p]={m:all(x[m] for x in pair) for m in methods}
    for (arm,fam,o,c),ps in sorted(keys.items()):
        sourcevals={k:v for k,v in gr.items() if k[:4]==(arm,fam,o,c)}
        r=dict(model=arm,family=fam,order=o,cue=c,pairs=len(ps),items=2*len(ps))
        for m in methods:
            r[m+'_pairs']=sum(v[m] for v in ps.values());r[m+'_items']=sum(x[m] for pair in sourcevals.values() for x in pair)
        scores.append(r)
    contrast=[]; robust=[]
    def compare(typ,a,b,ap,bp):
        assert set(ap)==set(bp)
        for m in methods:
            rec=sum(not x[m] and bp[k][m] for k,x in ap.items());sp=sum(x[m] and not bp[k][m] for k,x in ap.items())
            contrast.append(dict(kind=typ,first=' / '.join(a),second=' / '.join(b),metric=m,source_pairs=len(ap),corrected=rec,spoiled=sp,paired_2s_p=pvalue(rec,sp)))
    for a_key,a in keys.items():
        arm,fam,o,c=a_key
        for b_key,b in keys.items():
            br,bfam,bo,bc=b_key
            if fam!=bfam:continue
            if arm=='loom' and br in ('pythia','mhc') and o==bo and c==bc:compare('model',b_key,a_key,b,a)
            if arm==br and o==bo and c=='cloze' and bc=='question':compare('cue',a_key,b_key,a,b)
            if arm==br and o=='bindings_first' and bo=='values_first' and c==bc:compare('order',a_key,b_key,a,b)
    for arm in ARMS:
        for fam in sorted({x['family'] for x in cases_by.values()}):
            variants=[v for (model,f,_,_),v in keys.items() if model==arm and f==fam]
            pairs=sorted(set().union(*variants)); nrender={p:sum(p in v for v in variants) for p in pairs}; assert len(set(nrender.values()))==1
            for m in methods:
                passed=[sum(v[p][m] for v in variants if p in v) for p in pairs]
                denominator=nrender[pairs[0]]
                robust.append(dict(model=arm,family=fam,metric=m,source_pairs=len(pairs),renderings_per_source=denominator,all_renderings=sum(n==denominator for n in passed),any_renderings=sum(n>0 for n in passed),mean_source_success=statistics.mean(passed)/denominator))
    # Binary change on a source pair's all-rendering robustness, keeping each source as one unit.
    for fam in sorted({x['family'] for x in cases_by.values()}):
        by={}
        for arm in ARMS:
            variants=[v for (model,f,_,_),v in keys.items() if model==arm and f==fam]
            by[arm]={p:{m:all(v[p][m] for v in variants if p in v) for m in methods} for p in set().union(*variants)}
        for arm in ('pythia','mhc'):compare('all renderings',(arm,fam),('loom',fam),by[arm],by['loom'])
    csvfile('scores.csv',scores);csvfile('paired-changes.csv',contrast);csvfile('source-robustness.csv',robust);jlines(ROOT/'joined.jsonl',joined)
    write(ROOT/'analysed.json',dict(response_items=len(joined),n_source_pairs=len(set(c['source_pair'] for c in cases_by.values())),blind_labels=sum(bool(x) for x in judged.values()),blind_total=len(judged),frozen_blind_sha256=sha(ROOT/'blind-decisions.json'),inputs={m:read(ROOT/'results'/m/'latest.json')['summary'] for m in ARMS}))
if __name__=='__main__':main()
