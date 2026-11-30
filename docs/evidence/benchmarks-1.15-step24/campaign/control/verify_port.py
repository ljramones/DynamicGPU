"""Independently recompute full-vocabulary reference errors and strict cache invariants from saved vectors."""
from pathlib import Path
import csv, json, numpy as np

R=Path('/private/tmp/step24-loomport/results')
C=Path('/private/tmp/step24/audit')
def values(where, name):
    a=np.fromfile(where/(name+'.f32'),dtype='<f4').reshape(-1,50304)
    assert np.isfinite(a).all()
    return a
def main():
    C.mkdir(exist_ok=True)
    author=R/'oracle/latest';master=values(author,'long')
    assert master.shape==(6,50304)
    detail=[]
    for device in ('cpu','mps'):
        w=R/('java-'+device)/'latest'
        pref=values(w,'long')
        inc=np.concatenate([values(w,k) for k in ('chunkHead','chunkMiddle','chunkLate','chunkEnd')])
        assert pref.shape==inc.shape==master.shape
        assert inc[-1].tobytes()==values(w,'unchangedFork')[0].tobytes()
        for source,test in [('full',pref),('incremental',inc)]:
            for i,pos in enumerate((0,31,127,1023,2046,2047)):
                a=master[i].astype('d');b=test[i].astype('d');d=b-a
                detail.append(dict(device=device,route=source,position=pos,vocabulary=len(a),bit_identical=master[i].tobytes()==test[i].tobytes(),
                    top_identical=bool(a.argmax()==b.argmax()),abs_max=np.abs(d).max(),relative_l2=np.linalg.norm(d)/np.linalg.norm(a)))
    with (C/'loom-full-logit-check.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,detail[0].keys(),lineterminator='\n');wr.writeheader();wr.writerows(detail)
    print('Recomputed 24 long-boundary full-vocabulary comparisons directly and verified unchanged forks on CPU and MPS.')
if __name__=='__main__':main()
