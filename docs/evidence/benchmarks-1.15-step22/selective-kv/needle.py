"""Secondary retrieval-page diagnostic; keep the primary gate and thresholds frozen."""
import math
import numpy as np
from offline import HD,PAGE,GQA,SCALE,bound_select,order_with_ends,select
from config import *

def main():
    folder=select(ROOT/'results/retrieval32')
    fact_page=read(ROOT/'retrieval-fixture/fixture.json')['fact_position']//PAGE
    assert fact_page==2
    out=[]
    for layer in range(32):
        pool=np.memmap(folder/f'keys-{layer}.f16',dtype='<f2',mode='r').reshape(-1,8,PAGE,HD)
        for call in (1,2):
            query=np.fromfile(folder/f'q-{call}-{layer}.f16',dtype='<f2').reshape(8,4,HD).astype('float64')
            n=DEPTH+call; p=math.ceil(n/PAGE); counts=np.full(p,PAGE); counts[-1]=n-(p-1)*PAGE
            for group in range(8):
                keys=pool[:p,group].astype('float64');q=query[group]
                lo=keys.min(axis=1);hi=keys.max(axis=1)
                lo[-1]=keys[-1,:counts[-1]].min(axis=0);hi[-1]=keys[-1,:counts[-1]].max(axis=0)
                pad=1e-12*(1+np.maximum(abs(lo),abs(hi))@abs(q).T*SCALE)
                upper_scores=(hi@np.maximum(q,0).T+lo@np.minimum(q,0).T)*SCALE+pad
                scores=((keys.reshape(-1,HD)@q.T)*SCALE).reshape(p,PAGE,GQA)
                scores[-1,counts[-1]:]=-np.inf
                masses=np.exp(scores-scores.max(axis=(0,1))).sum(axis=1)
                proportion=masses[fact_page]/masses.sum(axis=0)
                shift=upper_scores.max(axis=0)
                upper=np.exp(np.log(counts)[:,None]+upper_scores-shift)*(1+1e-12)
                lower=masses*np.exp(scores.max(axis=(0,1))-shift)*np.exp(-pad)
                kept={a:[] for a in ('bounded','fixed25','oracle25')}
                for h in range(GQA):
                    order=order_with_ends(upper_scores[:,h])
                    bounded,_=bound_select(order,upper[:,h],lower[:,h]);budget=math.ceil(.25*p)
                    kept['bounded'].append(fact_page in bounded)
                    kept['fixed25'].append(fact_page in order[:budget])
                    kept['oracle25'].append(fact_page in order_with_ends(masses[:,h])[:budget])
                for h in range(GQA):
                    out.append(dict(call=call,layer=layer,query_head=group*GQA+h,kv_head=group,
                        gold_page=fact_page,gold_page_mass=proportion[h],
                        **{a+'_kept_by_head':int(v[h]) for a,v in kept.items()},
                        **{a+'_kept_by_group':int(any(v)) for a,v in kept.items()}))
    dest=ROOT/'analysis/retrieval32';write_rows(dest/'fact-page.csv',out)
    summary={}
    for call in [1,2]:
        data=[r for r in out if r['call']==call]
        peak=max(data,key=lambda r:r['gold_page_mass'])
        summary[call]=dict(queries=len(data),max_mass=peak['gold_page_mass'],peak_layer=peak['layer'],peak_query_head=peak['query_head'],
            peak_group_membership={a:peak[a+'_kept_by_group'] for a in kept},
            group_fraction={a:sum(r[a+'_kept_by_group'] for r in data)/len(data) for a in kept})
    save(dest/'fact-page.json',summary)
    print('retrieval page',summary)
if __name__=='__main__':main()
