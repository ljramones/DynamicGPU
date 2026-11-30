"""Second implementation of score and token-legality checks after blind answers have been sealed."""
import csv
from collections import Counter,defaultdict
from common import ROOT,OLD,ARMS,read,lines,sha,write,cases
from pathlib import Path
from tokenizers import Tokenizer

def main():
    originals={r['id']:r for r in cases()}
    stats={};all_output=lines(ROOT/'joined.jsonl');assert len(all_output)==3*len(originals)
    joined={(r['model'],r['id']):r for r in all_output}
    score=defaultdict(list);model_checks={}
    for a in ARMS:
        t=Tokenizer.from_file(str(OLD/'assets'/a/'tokenizer.json'))
        d=Path(read(ROOT/'results'/a/'latest.json')['attempt'])
        predictions=lines(d/'predictions.jsonl');assert len(set(r['id'] for r in predictions))==len(originals)==len(predictions)
        ctrl=0;firsts=0
        for p in predictions:
            c=originals[p['id']];j=joined[a,c['id']]
            ids=t.encode(c['prompt'],add_special_tokens=False).ids
            opts=[t.encode(c['prompt']+' '+word,add_special_tokens=False).ids[-1] for word in c['choices']]
            assert p['choice_ids']==dict(zip(c['choices'],opts))
            assert p['generated_ids'][0]==p['top_id'] and len(p['generated_ids']) in range(1,9)
            assert p['answer']==t.decode(p['generated_ids'],skip_special_tokens=True)
            assert max(p['choice_logits'].values())<=p['top_logit']
            assert p['top_vocab_text']==t.decode([p['top_id']],skip_special_tokens=False)
            conditional=max(c['choices'],key=lambda k:p['choice_logits'][k])
            vals=(conditional==c['gold'],p['top_id']==p['choice_ids'][c['gold']],j['assertion']==c['gold'])
            assert vals==(j['best4'],j['unrestricted1'],j['generated'])
            score[(a,c['family'],c['order'],c['cue'],c['pair'])].append(vals)
            ctrl+=int(c['step23_control']);firsts+=1
        assert ctrl==112
        model_checks[a]=dict(inputs=firsts,verbatim_controls=ctrl)
    aggregate=defaultdict(lambda:[0,0,0])
    for k,rs in score.items():
        assert len(rs)==2
        out=aggregate[k[:-1]]
        for i in range(3):out[i]+=int(rs[0][i] and rs[1][i])
    with (ROOT/'scores.csv').open() as f:tbl=list(csv.DictReader(f))
    assert len(tbl)==len(aggregate)
    for row in tbl:
        k=(row['model'],row['family'],row['order'],row['cue'])
        assert aggregate[k]==[int(row[x+'_pairs']) for x in ('best4','unrestricted1','generated')]
    write(ROOT/'independent-check.json',{'rows_checked':len(joined),'score_cells_checked':3*len(aggregate),'models':model_checks,'joined_sha256':sha(ROOT/'joined.jsonl')})
if __name__=='__main__':main()
