"""Length of the longest contiguous continuation token sequence that already occurs in the occupied prefix."""
import csv,json
from pathlib import Path
from collections import defaultdict
r=Path(__file__).resolve().parents[1]
def longest(prefix, suffix):
    # Only prefix positions with the same starting token can extend a match.
    starts=defaultdict(list)
    for i,t in enumerate(prefix): starts[t].append(i)
    best=0;match=None
    for i,t in enumerate(suffix):
        if len(suffix)-i<=best:break
        for j in starts[t]:
            if len(prefix)-j<=best or suffix[i+best]!=prefix[j+best]:continue
            n=0
            while n<len(suffix)-i and n<len(prefix)-j and suffix[i+n]==prefix[j+n]:n+=1
            if n>best:best=n;match=(i,j)
            if best==len(suffix)-i:break
    return dict(tokens=best,continuation_offset=match[0] if match else None,prefix_position=match[1] if match else None)
src=Path('/private/tmp/step20-model/fixtures');out={}
for f in ['legacy32','independent32','seam24']:
    d=24574 if f=='seam24' else 32768
    ids=[int(x['input_token']) for x in csv.DictReader((src/(f+'.csv')).open())]
    out[f]={}
    for i in range(0,len(ids)-d,128):out[f][f'{i+1}-{i+128}']=longest(ids[:d],ids[d+i:d+i+128])
    out[f]['entire']=longest(ids[:d],ids[d:])
(r/'results/overlap.json').write_text(json.dumps(out,indent=2)+'\n')
for k,v in out.items(): print(k,v['entire'])
