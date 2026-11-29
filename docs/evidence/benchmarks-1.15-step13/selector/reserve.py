from pathlib import Path
import csv
r=Path('/private/tmp/dynamisgpu-step13-selector-candidate')
d=r/'docs/evidence/benchmarks-1.15-step13-selectors'
fields='section m n k layout batch input output epilogue'.split()
def sig(row):return tuple(str(row[k]) for k in fields[1:])
seen=set()
for f in (r/'docs/evidence').rglob('*.csv'):
    if f.stat().st_size<4_000_000:
        with f.open(errors='replace') as stream:
            a=csv.DictReader(stream)
            if a.fieldnames and set(fields[1:])<=set(a.fieldnames):seen.update(sig(i) for i in a)
for ph,qs,ordinary,b4 in [
 ('extra',[(14,3245,4352),(14,3279,4608),(14,3417,5376),(14,3641,6912),(14,3745,7168),(14,3791,7424),(14,3905,7936),(14,4033,8192),(15,3219,5120),(15,3463,6144),(15,3685,6656),(15,3849,7168),(16,3259,4096),(16,3347,5376),(16,3375,5888),(16,3401,6144),(16,3485,6912),(16,3609,7424),(16,3715,7936),(16,3985,8192)],[(5,4104,3648),(5,4176,3872),(5,4208,3952),(5,4248,4112),(5,4352,4272),(5,4416,4464),(5,4568,4592),(5,4688,4352)],[(13,432,3008),(14,464,2304),(14,512,2432),(14,544,2560),(15,448,2368),(15,472,2624),(15,504,3168),(15,528,3904),(16,448,4512)]),
 ('reserve',[(13,3321,5632),(14,3191,6400),(14,3223,4608),(14,3285,5376),(14,3447,5888),(14,3601,6400),(14,3749,6912),(14,3857,7680),(14,4013,8192),(15,3261,4864),(15,3345,5888),(15,3481,6400),(15,3647,6912),(15,3833,7936),(16,3211,4608),(16,3269,5376),(16,3367,5888),(16,3443,6400),(16,3529,6912),(16,3661,7680),(16,3865,7936),(16,4007,8192)],[(5,4080,3760),(5,4152,3824),(5,4200,3936),(5,4248,4016),(5,4288,4176),(5,4352,4144),(5,4416,4336),(5,4464,4400),(5,4512,4464),(5,4592,4400),(4,4312,4288),(6,4304,4320)],[(13,448,2880),(14,456,2352),(14,496,2528),(14,536,2656),(15,448,2496),(15,472,2768),(15,504,3152),(15,528,3808),(15,552,4080),(16,456,4192),(16,480,4320)])]:
    def row(section,m,n,k,lay,b,input='FP16',out='FP32'):
        return dict(zip(fields,(f's13-{ph}-{section}',m,n,k,lay,b,input,out,'NONE')))
    kinds={'q6k':[row('q1',m,n,k,'B^T',1,t,o) for m,n,k in qs for t,o in [('FP16','FP16'),('BF16','FP32')]],
           'dense':[row('ord',m,n,k,'B',1) for m,n,k in ordinary]+[row('b4',m,n,k,'B^T',4) for m,n,k in b4]}
    for kind,rows in kinds.items():
        keys=set(sig(x) for x in rows);assert len(rows)==len(keys) and not keys&seen,keys&seen;seen.update(keys)
        with (d/f'{ph}-{kind}.csv').open('w',newline='') as out:
            w=csv.DictWriter(out,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
