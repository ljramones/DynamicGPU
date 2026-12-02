"""Supplement exact first-ID scoring with case-insensitive surface words and blinded label agreement."""
from pathlib import Path
import csv,json,shutil
from collections import defaultdict,Counter
from common import ROOT,ARMS,read,write,sha,lines,cases
def main():
    a=read(ROOT/'blind-decisions.json');src=Path('/private/tmp/step24/audit/independent-blind.json')
    assert sha(src)=='148bead4650d8a39e0138985a76faece984984717fb058b0c8227f32ace821f6'
    shutil.copy2(src,ROOT/'independent-blind.json');b=read(src)
    assert a['input']==b['input_sha']==sha(ROOT/'blind-fragments.jsonl')
    assert set(b['by_ref'])=={r['ref'] for r in a['labels']}
    rr=lines(ROOT/'blind-fragments.jsonl');occ={r['ref']:r['occurrences'] for r in rr}
    dif=[r for r in a['labels'] if (b['by_ref'][r['ref']] or '')!=r['label']]
    write(ROOT/'blind-agreement.json',dict(fragments=len(rr),affected_responses=sum(occ.values()),agreements=len(rr)-len(dif),disagreements=len(dif),changed_response_labels=sum(occ[r['ref']] for r in dif),independent_sha256=sha(src)))
    assert not dif,'Add a per-model sensitivity table if ratings disagree'
    cs={r['id']:r for r in cases()}; joined={(r['model'],r['id']):r for r in lines(ROOT/'joined.jsonl')}; recs=[]; controls=[]
    for m in ARMS:
        d=Path(read(ROOT/'results'/m/'latest.json')['attempt']);rs=lines(d/'predictions.jsonl');group=defaultdict(list);base=defaultdict(list)
        for r in rs:
            case=cs[r['id']];j=joined[m,r['id']]
            group[r['family'],r['order'],r['cue'],r['source_pair']].append((j['unrestricted1'],r['top_vocab_text'].strip().casefold()==case['gold'].casefold(),j['generated']))
            if r['step23_control']:
                base[r['family'],r['source_pair']].append((j['best4'],j['unrestricted1'],j['generated']))
        for fam,o,c in sorted({k[:3] for k in group}):
            ps=[v for k,v in group.items() if k[:3]==(fam,o,c)]
            for v in ps:assert len(v)==2
            recs.append(dict(model=m,family=fam,order=o,cue=c,source_pairs=len(ps),**{n:sum(x[0][i] and x[1][i] for x in ps) for i,n in enumerate(('exact_gold_id','casefold_first_word','generated_assertion'))}))
        for fam in sorted({k[0] for k in base}):
            ps=[v for k,v in base.items() if k[0]==fam];assert all(len(v)==2 for v in ps)
            controls.append(dict(model=m,family=fam,source_pairs=len(ps),**{n:sum(x[0][i] and x[1][i] for x in ps) for i,n in enumerate(('best4','exact_gold_id','generated_assertion'))}))
    for fn,rows in [('first-word-sensitivity.csv',recs),('original-controls.csv',controls)]:
        with (ROOT/fn).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
