"""Verify raw captures, regenerate paired comparisons and assemble the compact model evidence."""
import hashlib,json,shutil,tempfile,zipfile
from pathlib import Path
from run import *
from summarize import analyze
def fmt(v):return f'{v:.3f}'
def table(head,rs):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|',*['| '+' | '.join(map(str,r))+' |' for r in rs]])
def verify(scope):
    dst=OUT/scope;s=read(dst/'summary.json')
    attempts=[Path(p) for p in s['attempts']]
    assert all(sha(dst/p)==dig for p,dig in s['ledger_sha256'].items())
    with tempfile.TemporaryDirectory() as tmp:
        chk=Path(tmp);analyze(scope,attempts,chk)
        assert read(chk/'summary.json')==s,'Recomputation of timing and all numerical gates'
    n=0;meta=read(F/'fixtures.json')[scope];depth=meta['depth']
    for d in attempts:
        h=rows(d/'hashes.csv')
        for v in h:
            p=d/v['arm']/f"logits-{v['position']}.f32";assert p.stat().st_size==4*VOCAB and sha(p)==v['sha256'];n+=1
        metrics_idx={(v['arm'],int(v['position'])):v for v in rows(d/'agreement.csv')}
        positions={depth-1,depth,depth+63,depth+meta['steps']-1}
        if meta['steps']==512:positions.update([depth+127,depth+128,33023,33024,depth+383])
        else:positions.update([24575,24576])
        for pos in positions:
            for a in ('stock','exact'):
                x=metrics(logits(d/'native'/f'logits-{pos}.f32')[0],logits(d/a/f'logits-{pos}.f32')[0])
                prior=metrics_idx[a,pos]
                assert all(str(val)==prior[key] for key,val in x.items())
    verify=[]
    confirmations=R/'confirmations'/scope
    for completed in sorted(confirmations.glob('attempt-*/summary.json')):
        x=read(completed);p=Path(x['attempt'])
        assert p==completed.parent
        assert all(sha(p/key)==dg for key,dg in x['ledgers'].items())
        hashes=rows(p/'hashes.csv')
        for h in hashes:assert sha(p/h['arm']/f"logits-{h['position']}.f32")==h['sha256']
        assert sum(h['sha256']==h['prior_stock_sha256']==h['prior_exact_sha256'] for h in hashes)==x['identical']
        v=rows(p/'pairs.csv')
        for w,z in x['windows'].items():
            xx=[float(vv['saved_ms']) for vv in v if vv['window']==w];assert len(xx)==4 and z['wins']==sum(e>0 for e in xx) and abs(z['saved_ms']-mean(xx))<=1e-12
        verify.append(x['vectors'])
    return dict(scope=scope,verified_raw_vectors=n,confirmation_verified=sum(verify),timing_totals_recomputed=True,sampled_scores_recomputed=True)
def build():
    verification=[verify(s) for s in SCOPES]
    ds={s:read(OUT/s/'summary.json') for s in SCOPES}
    bits=read(F/'fixtures.json')
    output=['# Step 20 continuous model responses','Times include the complete full-vocabulary synchronous call on the 40-core M4 Max. The original 32K fixture extends the original source document. The independent fixture extends the same Sherlock Holmes passage. Neither 512-token trajectory resets its KV state between windows. Reruns begin from each model’s original prefix. The 24K case uses 128 advancing calls from 24,574 occupied keys.','## Packaged wall timings']
    rr=[]; gates=[]; nums=[]
    for scope in SCOPES:
        s=ds[scope]
        for w,n in s['windows'].items():
            rr.append([scope,w,fmt(n['stock_ms']),fmt(n['exact_ms']),fmt(n['native_ms']),f"{n['native_share']:.1%}",f"{n['mean_saved_ms']:+.3f}",f"{n['wins']}/8", ' / '.join(f'{v:+.3f}' for v in n['fork_saved_ms'])])
        gates.append([scope,s['extension_or_seam_gate'],s['per_new_window_gates'],s['unchanged_window_pass'],s['performance_pass'],s['numerical_pass'],s['model_admission']])
        for arm,n in s['numerics'].items():
            nums.append([scope,arm,n['positions'],n['native_passed'],n['top1'],f"{n['worst_kl']:.6f}",fmt(n['worst_abs']),len(s['exact_stock_failures']) if arm=='exact' else '—'])
    output.extend([table(['Fixture','Calls','Stock ms/token','Extended ms/token','Native ms/token','Candidate native share','ms saved/token','Wins','Fresh-set gains'],rr),'All whole-response rows use the synchronous outer wall clock; individual windows use the sum of their complete-call timers. Native share uses the contemporaneous control.','## Numerical and admission results',table(['Fixture','Route','Positions','Native passes','Top-one agreements','Worst KL','Worst abs','Candidate-stock mismatched hashes (both sets)'],nums),table(['Fixture','Extension or seam speed','New 128-call windows','Old window control','Combined speed','Numerical','Model admission'],gates),'The speed gate at 32K additionally requires positive total-trajectory savings. Each numerical gate includes every full FP32 vector, cross-process replication and the frozen 129 earlier vectors on the two 32K inputs. Actual-selection diagnostics and fragmented-page tests are documented separately.'])
    selected=['legacy32','independent32'] if all(ds[k]['model_admission'] for k in SCOPES[:2]) else []
    if ds['seam24']['model_admission']:selected.append('seam24')
    confirm=[]
    for scope in SCOPES:
        for p in sorted((R/'confirmations'/scope).glob('attempt-*/summary.json')):
            a=read(p);binary=a['inputs']['cp']['exact'][3]
            name='only24' if 'only24' in binary else 'only32' if 'only32' in binary else 'combined'
            for w,info in a['windows'].items():
                confirm.append([scope,name,w,info['wins'],fmt(info['saved_ms']),f"{a['identical']}/{a['vectors']}",a['accepted']])
    if confirm:output+=['## Fresh release confirmation',table(['Fixture','Package','Window','Wins of 4','Mean ms saved','Exact frozen vectors','Fixture admission'],confirm)]
    (R/'findings.md').write_text('\n\n'.join(output)+'\n')
    dump(R/'model-checks.json',dict(verified=verification,model_admitted_scopes=selected,admission={s:d['model_admission'] for s,d in ds.items()}))
    with tempfile.TemporaryDirectory() as tmp:
        b=Path(tmp)
        def cp(p,label):
            dest=b/label;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,dest)
        for n in ['protocol.md','findings.md','build.py','prepare.py','page-protocol.md','confirm_page.py','verify_page.py','page-confirmation-seal.json','run.py','summarize.py','confirm.py','review.py','Resident20.java','ready.py','ready.json','confirmation-seal.json','model-checks.json','recoveries.json','support/score.py','support/step13_reference.py','build/native.cpp','build/build.json']:cp(R/n,n)
        for p in F.iterdir():
            if p.is_file():cp(p,'fixtures/'+p.name)
        for scope in SCOPES:
            for s,nm in [(OUT/scope,'ordinary'),(R/'confirmations'/scope,'confirmation')]:
                if not s.exists():continue
                for p in s.rglob('*'):
                    if not p.is_file():continue
                    if p.suffix=='.json' or p.suffix=='.csv' and (p.parent==s or nm=='confirmation' or p.name=='origins.csv'):
                        cp(p,nm+'/'+scope+'/'+str(p.relative_to(s)))
        manifest=b/'SHA256SUMS'
        manifest.write_text(''.join(f'{sha(p)}  {p.relative_to(b)}\n' for p in sorted(b.rglob('*')) if p.is_file()))
        z=R/'step20-model-review.zip'
        with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as a:
            for p in sorted(b.rglob('*')):
                if p.is_file():a.write(p,p.relative_to(b))
        with zipfile.ZipFile(z) as a:
            assert a.testzip() is None
            for line in a.read('SHA256SUMS').decode().splitlines():
                h,n=line.split('  ',1);assert hashlib.sha256(a.read(n)).hexdigest()==h
    print('Verified model ZIP',z,z.stat().st_size,sha(z),flush=True)
if __name__=='__main__':build()
