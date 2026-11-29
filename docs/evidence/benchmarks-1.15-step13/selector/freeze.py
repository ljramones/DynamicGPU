from pathlib import Path
import csv, hashlib
from itertools import product
r=Path('/private/tmp/dynamisgpu-step13-selector-stock')
d=r/'docs/evidence/benchmarks-1.15-step13-selectors'
s12=r/'docs/evidence/benchmarks-1.15-step12/selectors'
fields='section m n k layout batch input output epilogue'.split()
allold=set()
def sig(row):
    return tuple(str(row[k]) for k in fields[1:])
for f in (r/'docs/evidence').rglob('*.csv'):
    if f.is_file() and f.stat().st_size<4_000_000 and d not in f.parents:
        with f.open(errors='replace') as stream:
            rows=csv.DictReader(stream)
            if rows.fieldnames and set(fields[1:])<=set(rows.fieldnames):
                for row in rows:allold.add(sig(row))
def row(sec,m,n,k,b,lay,typ='FP16',out='FP32',epi='NONE'):
    return dict(zip(fields,[sec,m,n,k,lay,b,typ,out,epi]))
def populate(phase):
    short=phase[0]
    q=[]; dense=[]
    def qp(m,n,k,*types,epi='NONE'):
        for typ in (types or ('FP16','BF16')):
            q.append(row(f's13-{short}-q1',m,n,k,1,'B^T',typ,'FP16' if typ=='FP16' else 'FP32',epi))
    def ordinary(m,n,k):dense.append(row(f's13-{short}-ord',m,n,k,1,'B'))
    def b4(m,n,k,epi='NONE'):dense.append(row(f's13-{short}-b4',m,n,k,4,'B^T',epi=epi))
    if phase=='discovery':
        for n in [3169,3200,3201,3239,3265,3328,3393,3457,3520,3649]:
            for m in [14,16]: qp(m,n,6144)
        for m,n,k in [(13,3239,6144),(15,3239,6144),(15,3393,6400),(16,3393,6400),(14,3239,4096),(14,3239,5120),(14,3239,5632),(14,3239,8192),(16,3393,5632),(16,3393,8192),(15,3521,7168),(14,3713,7680),(16,3680,7680)]:
            qp(m,n,k)
        for m,n,k in [(5,3896,3584),(5,4088,4096),(5,4096,4096),(5,4120,3968),(5,4168,3840),(5,4216,3968),(5,4240,3840),(5,4272,4096),(5,4328,4096),(5,4408,4224),(5,4464,4352),(5,4528,4480),(5,4600,4096),(5,4728,4480),(5,4376,3072),(5,4360,4864),(4,4248,3968),(6,4256,4096),(5,4024,3584)]:ordinary(m,n,k)
        for m,n,k in [(15,488,3328),(14,584,3200),(14,488,3328),(16,488,3328),(13,488,3328),(15,448,3328),(15,472,3328),(15,504,3328),(15,512,3328),(15,520,3328),(15,544,3328),(15,576,3328),(15,488,2048),(15,488,2560),(15,488,4096),(15,488,4608),(14,480,3072),(16,464,3840)]:b4(m,n,k)
    else:
        for m,n,k in [(14,3183,5888),(14,3213,5888),(14,3247,6400),(14,3281,6656),(14,3327,5632),(14,3359,7168),(14,3425,6912),(14,3487,5888),(14,3553,7424),(14,3643,6656),(14,3743,6912),(14,3263,5376),(14,3253,7936),(15,3221,5888),(15,3287,6400),(15,3361,6912),(15,3449,6656),(15,3559,7168),(16,3227,5888),(16,3277,6656),(16,3353,6912),(16,3411,6656),(16,3493,7424),(16,3571,7680),(13,3283,6656)]:qp(m,n,k)
        qp(14,3297,6400,epi='RESIDUAL');qp(16,3383,6912,epi='RESIDUAL')
        for m,n,k in [(5,4064,3712),(5,4136,3904),(5,4192,4000),(5,4224,4128),(5,4264,3888),(5,4312,4160),(5,4384,4256),(5,4424,4368),(5,4488,4384),(5,4536,4448),(5,4608,4176),(5,4376,4736),(4,4256,4000),(6,4336,4256)]:ordinary(m,n,k)
        for m,n,k in [(14,456,3136),(14,496,3456),(14,568,3264),(15,440,3136),(15,464,3232),(15,480,3424),(15,496,3488),(15,508,3552),(15,536,3584),(15,560,3488),(15,480,2400),(15,480,4352),(16,456,3552),(16,480,3392),(16,508,3584)]:b4(m,n,k)
    return {'dense':dense,'q6k':q}
def write(name,data):
    with (d/name).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(data)
seen=set()
for phase in ['discovery','holdout']:
    for kind,rows in populate(phase).items():
        assert len(rows)==len(set(sig(x) for x in rows))
        s=set(sig(x) for x in rows);assert not s&seen
        if phase=='holdout': assert not s&allold,s&allold
        seen.update(s);write(f'{phase}-{kind}.csv',rows)
for kind in ['dense','q6k']:
    with (s12/f'holdout-{kind}.csv').open() as f: write(f'regression-{kind}.csv',list(csv.DictReader(f)))
print(len(allold),'archived configurations checked')
