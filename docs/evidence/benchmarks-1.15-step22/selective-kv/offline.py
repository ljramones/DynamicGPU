"""Offline CPU replay. All reported bandwidth numbers are payload-accounting estimates."""
import os
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse, math
from datetime import datetime,timezone
import numpy as np
from config import *

HD=128
PAGE=64
GQA=4
META=HD*2*2+4
EPS=.005
ARMS=('bounded','fixed25','oracle25')
SCALE=float(np.float32(1/math.sqrt(HD)))

def order_with_ends(values):
    count=len(values)
    middle=np.argsort(-values[1:-1],kind='stable')+1
    return np.r_[0,count-1,middle]

def bound_select(order, upper, lower):
    # Upper bounds and exact read masses share a constant exponent shift. Accumulate
    # *remaining* bounds in reverse so a tiny tail is never obtained by subtraction.
    reverse=np.cumsum(upper[order][::-1],dtype=np.float64)[::-1]
    tails=np.r_[reverse[1:],0.]
    seen=np.cumsum(lower[order],dtype=np.float64)
    ratio=tails/np.maximum(tails+seen,np.finfo(np.float64).tiny)
    safe=np.flatnonzero((np.arange(len(order))>=1)&(ratio<=EPS*(1-1e-12)))
    if not len(safe): raise AssertionError('Reading every page must terminate')
    count=int(safe[0])+1
    return order[:count],float(ratio[count-1])

def replay(keys, values, query, metal, n):
    pages=math.ceil(n/PAGE)
    counts=np.full(pages,PAGE); counts[-1]=n-(pages-1)*PAGE
    if keys.shape!=(pages,PAGE,HD) or query.shape!=(GQA,HD): raise ValueError('Replay shapes')
    assert all(np.all(np.isfinite(a)) for a in (keys,values,query,metal))
    # Min/max are exact representable FP16 cache words. Last page only sees live keys.
    lo=keys.min(axis=1);hi=keys.max(axis=1)
    lo[-1]=keys[-1,:counts[-1]].min(axis=0);hi[-1]=keys[-1,:counts[-1]].max(axis=0)
    pos=np.maximum(query,0.);neg=np.minimum(query,0.)
    upper_scores=(hi@pos.T+lo@neg.T)*SCALE
    # FP64 round-up allowance exceeds 128-term dot accumulation error plus multiplication.
    abs_bound=(np.maximum(abs(lo),abs(hi))@abs(query).T)*SCALE
    pad=1e-12*(1+abs_bound)
    upper_scores+=pad
    scores=(keys.reshape(-1,HD)@query.T).reshape(pages,PAGE,GQA)*SCALE
    scores[-1,counts[-1]:]=-np.inf
    assert np.all(scores.max(axis=1)<=upper_scores)
    weight=np.exp(scores-scores.max(axis=(0,1),keepdims=True))
    masses=weight.sum(axis=1)
    weighted=weight.transpose(0,2,1)@values
    dense=weighted.sum(axis=0)/masses.sum(axis=0)[:,None]
    vmax=np.linalg.norm(values.reshape(-1,HD)[:n],axis=1).max()
    vmax=float(np.nextafter(np.float32(vmax),np.float32(np.inf)))
    assert vmax>0
    dense_norm=np.linalg.norm(dense,axis=1)
    metal_rel=np.linalg.norm(dense-metal,axis=1)/np.maximum(dense_norm,1e-12)
    # Numerical scales cancel from every stopping rule. Clamp exponent range assumptions
    # rather than silently accepting underflow on unusual captures.
    shift=upper_scores.max(axis=0)
    log_upper=np.log(counts)[:,None]+upper_scores-shift
    lower=masses*np.exp(scores.max(axis=(0,1))-shift)[None,:]*np.exp(-pad)
    assert log_upper.max()<710 and log_upper.min()>-700 and np.all(lower>0)
    upper=np.exp(log_upper)*(1+1e-12)
    budget=math.ceil(pages*.25)
    masks={arm:np.zeros((pages,GQA),bool) for arm in ARMS}; stops=[]
    for h in range(GQA):
        order=order_with_ends(upper_scores[:,h])
        chosen,bound=bound_select(order,upper[:,h],lower[:,h])
        masks['bounded'][chosen,h]=True;stops.append(bound)
        masks['fixed25'][order[:budget],h]=True
        # This comparator has free access to dense scores. It is unattainable as a cheap selector.
        masks['oracle25'][order_with_ends(masses[:,h])[:budget],h]=True
    result=[]
    for arm,mask in masks.items():
        union=mask.any(axis=1);physical_pages=int(union.sum())
        chosen_values=weighted[union].sum(axis=0)/masses[union].sum(axis=0)[:,None]
        absolute=np.linalg.norm(chosen_values-dense,axis=1)
        coefficient=absolute/vmax
        drop_mass=masses[~union].sum(axis=0)/masses.sum(axis=0)
        if arm=='bounded':
            if not np.all(drop_mass<=np.array(stops)+1e-11): raise AssertionError('Omitted mass exceeded upper bound')
            if not np.all(coefficient<=2*np.array(stops)+1e-10): raise AssertionError('Attention residual exceeded guarantee')
        # Source index count is needed once per page in the dense path. Charge this same
        # small amount to each route for fair group-local estimates. Both arrays count.
        payload=int(counts[union].sum()*HD*4)
        dense_payload=n*HD*4
        metadata=0 if arm=='oracle25' else pages*META
        result.append(dict(arm=arm,pages=pages,read_pages=physical_pages,head_pages=mask.sum(axis=0),
            payload_bytes=payload,metadata_bytes=metadata,table_bytes=4*pages,dense_payload=dense_payload,
            read_bytes=payload+metadata+4*pages,dense_bytes=dense_payload+4*pages,
            padded_page_bytes=physical_pages*PAGE*HD*4+metadata+4*pages,
            relative=absolute/np.maximum(dense_norm,1e-12),vmax_scaled=coefficient,
            dropped=drop_mass,stop_bounds=stops if arm=='bounded' else [None]*GQA,
            metal_relative=metal_rel,metal_absolute=np.max(abs(dense-metal),axis=1),vmax=vmax))
    return result

def select(base):
    entries=sorted(base.glob('attempt-*/receipt.json'))
    if len(entries)!=1: raise RuntimeError(f'Expected one completed capture in {base}')
    return entries[0].parent

def summarize(scope,group_rows,head_rows):
    obj={}
    for arm in ARMS:
        g=[r for r in group_rows if r['arm']==arm]
        h=[r for r in head_rows if r['arm']==arm]
        byte_ratio=sum(x['read_bytes'] for x in g)/sum(x['dense_bytes'] for x in g)
        obj[arm]=dict(groups=len(g),heads=len(h),useful_read_fraction=byte_ratio,
            average_individual_fraction=float(np.mean([v['individual_pages']/v['pages'] for v in h])),
            average_union_fraction=float(np.mean([v['read_pages']/v['pages'] for v in g])),
            mean_attention_relative=np.mean([v['relative'] for v in h]),
            max_attention_relative=max(v['relative'] for v in h),
            p95_relative=np.quantile([v['relative'] for v in h],.95),
            max_vmax_scaled=max(v['vmax_scaled'] for v in h),
            max_actual_omitted_mass=max(v['omitted_mass'] for v in h),
            target_saved_bytes=byte_ratio<=.8)
    obj['dense_vs_metal']=dict(max_relative=max(x['dense_metal_relative'] for x in head_rows),
        p95_relative=np.quantile([x['dense_metal_relative'] for x in head_rows],.95),
        max_element_abs=max(x['dense_metal_max_element_abs'] for x in head_rows))
    obj['gate']=bool(obj['bounded']['target_saved_bytes'] and obj['bounded']['max_vmax_scaled']<=.01+1e-9 and obj['dense_vs_metal']['max_relative']<.005)
    return obj

def analyze(scope):
    folder=select(ROOT/'results'/scope)
    receipt=read(folder/'receipt.json')
    assert all(sha(folder/file)==h for file,h in receipt['files'].items()),'Capture hash mismatch'
    dest=ROOT/'analysis'/scope; dest.mkdir(parents=True,exist_ok=True)
    head_rows=[]; group_rows=[]
    for layer in range(32):
        sources={}
        for kind in ['keys','values']:
            sources[kind]=np.memmap(folder/f'{kind}-{layer}.f16',dtype='<f2',mode='r').reshape(-1,8,PAGE,HD)
        qp={};op={}
        for call in [1,LAST[scope]]:
            qp[call]=np.fromfile(folder/f'q-{call}-{layer}.f16',dtype='<f2').astype(np.float64).reshape(8,GQA,HD)
            op[call]=np.fromfile(folder/f'attention-{call}-{layer}.f16',dtype='<f2').astype(np.float64).reshape(8,GQA,HD)
        for group in range(8):
            k=sources['keys'][:,group].astype(np.float64);v=sources['values'][:,group].astype(np.float64)
            for call in [1,LAST[scope]]:
                n=DEPTH+call;pages=math.ceil(n/PAGE)
                results=replay(k[:pages],v[:pages],qp[call][group],op[call][group],n)
                for r in results:
                    base=dict(scope=scope,call=call,position=n-1,visible=n,layer=layer,kv_head=group,arm=r['arm'],pages=pages)
                    group_rows.append(dict(**base,**{key:r[key] for key in ['read_pages','payload_bytes','metadata_bytes','table_bytes','dense_payload','read_bytes','dense_bytes','padded_page_bytes']}))
                    for h in range(GQA):
                        head_rows.append(dict(**base,query_head=group*GQA+h,individual_pages=int(r['head_pages'][h]),
                            relative=r['relative'][h],vmax_scaled=r['vmax_scaled'][h],omitted_mass=r['dropped'][h],
                            max_vnorm=r['vmax'],mass_upper_individual=r['stop_bounds'][h],
                            dense_metal_relative=r['metal_relative'][h],dense_metal_max_element_abs=r['metal_absolute'][h]))
        print('analyzed',scope,layer,flush=True)
    write_rows(dest/'groups.csv',group_rows);write_rows(dest/'heads.csv',head_rows)
    summary=summarize(scope,group_rows,head_rows)
    summary['receipt_sha']=sha(folder/'receipt.json');summary['replay_sha']=sha(Path(__file__))
    summary['input_sha']=receipt['freeze'];summary['retrieval_control']=receipt['retrieval']
    save(dest/'summary.json',summary)
    print(scope,'gate',summary['gate'],summary['bounded']['useful_read_fraction'],flush=True)

def selftest():
    rng=np.random.default_rng(22)
    for n in (131,329):
        p=math.ceil(n/PAGE)
        k=rng.normal(size=(p,PAGE,HD));v=rng.normal(size=k.shape);q=rng.normal(size=(GQA,HD));a=np.zeros_like(q)
        r=replay(k,v,q,a,n)
        assert r[0]['max_vnorm'] if 'max_vnorm' in r[0] else r[0]['vmax']>0
        assert max(r[0]['dropped'])<=EPS
    # A strong score margin allows exactly the first and last pages, despite a large middle.
    p=8; k=np.zeros((p,PAGE,HD));v=np.ones_like(k); q=np.zeros((GQA,HD));q[:,0]=10;k[0,:,0]=100
    r=replay(k,v,q,np.ones_like(q),p*PAGE)
    assert r[0]['read_pages']==2 and max(r[0]['metal_relative'])<1e-12
    print('Replay invariants passed')

if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('scope',choices=(*LAST,'all','selftest'))
    scope=arg.parse_args().scope
    if scope=='selftest': selftest()
    else:
        for name in LAST if scope=='all' else [scope]: analyze(name)
