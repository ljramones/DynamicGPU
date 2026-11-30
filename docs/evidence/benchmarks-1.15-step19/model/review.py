"""Build a compact checked review of complete-model Step 19 measurements."""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from statistics import mean

from results import rows, summarize, write

ROOT=Path(__file__).resolve().parent
SCOPES=('legacy32','independent32','control4','resident32')
LABEL={'legacy32':'Original 32K','independent32':'Independent 32K','control4':'Original 4K','resident32':'Same graph, original 32K','control4-repeat':'Repeat 4K'}

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def data(path):return json.loads(path.read_text())
def table(columns,items):
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |',*['| '+' | '.join(map(str,r))+' |' for r in items]])

def review(*,src,dest):
    dest.mkdir(parents=True,exist_ok=True)
    stages=list(SCOPES)
    if (src/'control4-repeat/summary.json').exists():stages.append('control4-repeat')
    summaries={}
    for stage in stages:
        root=src/stage
        with tempfile.TemporaryDirectory() as temp:
            f=Path(temp)
            for file in root.glob('*.csv'):shutil.copy2(file,f/file.name)
            recalc=summarize(f,stage)
            if recalc!=data(root/'summary.json'):raise ValueError('Reporting disagrees with timing/numerical ledgers: '+stage)
        summaries[stage]=recalc
    captures={}
    for stage in ['legacy32','resident32']:
        rs=rows(src/stage/'hashes.csv')
        captures[stage]={(v['arm'],int(v['position'])):v['sha256'] for v in rs if v['fork']=='1'}
    matching={}
    for arm in ['stock','exact','wide']:
        matching[arm]=[p for p in range(32767,32896) if captures['resident32'][arm,p]!=captures['legacy32'][arm,p]]
    controls=['control4']+(['control4-repeat'] if 'control4-repeat' in summaries else [])
    def control_gate(a):
        summary=[summaries[k]['timing'][a] for k in controls]
        if len(summary)==1:return summary[0]['no_regression_gate']
        ratios=[v for g in summary for v in g['fork_ratios']]
        all_t=[r for scope in controls for r in rows(src/scope/'trajectories.csv')]
        ratio=sum(int(r['total_ns']) for r in all_t if r['arm']==a)/sum(int(r['total_ns']) for r in all_t if r['arm']=='stock')
        return summary[-1]['no_regression_gate'] and ratio<=1.01 and max(ratios[2:])<=1.02
    gates={}
    diagnosis=[]
    for a in ('exact','wide'):
        speed={k:summaries[k]['timing'][a]['speed_gate'] for k in ('legacy32','independent32')}
        numeric={k:summaries[k]['numerics'][a]['candidate_numerical_gate'] for k in stages}
        controls_ok=all(not summaries[k]['numerics'][c]['frozen_fail_positions'] and not summaries[k]['numerics'][c]['replication_fail_positions'] for k in stages for c in ('stock','native') if c in summaries[k]['numerics'])
        gates[a]=dict(speed=speed,control4_no_regression=control_gate(a),numerical_gates=numeric,packaged_graph_matches=not matching[a],
                      existing_oracle_and_replication=controls_ok,
                      all_model_gates=all(speed.values()) and control_gate(a) and all(numeric.values()) and not matching[a] and controls_ok)
    output=['# Step 19 · Complete-model trials', 'The two candidate packages were evaluated separately on the 40-core M4 Max, using complete 128-call continuations with full-vocabulary readback. Stock is the combined Step 18 down/K/V/batched-RoPE package. The two 32K passages have different continuations. The tested dispatch window covers 32,769–32,896 visible keys as each call appends one input to its occupied prefix. All output vectors used frozen teacher-forced token IDs.']
    ts=[]
    for scope,z in summaries.items():
        for arm,g in z['arms'].items():
            native=z['arms'].get('native')
            ts.append([LABEL[scope],arm,f'{g["ms_token"]:.3f}',f'{g["tok_s"]:.2f}',f'{g["response_s"]:.3f}',f'{g["tok_s"]/native["tok_s"]:.1%}' if native else '—',f'{g["ms_token"]-native["ms_token"]/.9:+.3f}' if native and arm!='native' else '—'])
    output+=['## Whole-response throughput',table(['Fixture','Arm','ms/token','tok/s','128 calls, s','Share of native','Saving to 90%, ms/token'],ts)]
    compared=[]
    for scope,z in summaries.items():
        for arm in ('exact','wide'):
            v=z['timing'][arm]
            g=v.get('speed_gate',v.get('no_regression_gate'))
            compared.append([LABEL[scope],arm,f'{v["mean_saved_ms"]:+.3f}',f'{v["wins"]}/{v["pairs"]}',' / '.join(f'{x:+.3f}' for x in v['fork_saved_ms']),f'{v["order_saved_ms"]["stock_first"]:+.3f} / {v["order_saved_ms"]["candidate_first"]:+.3f}',('Pass' if g else 'Miss') if g is not None else 'Diagnostic'])
    output+=['## Paired changes versus stock',table(['Fixture','Candidate','Mean ms saved/token','Strict wins','Fresh sets, ms saved','Stock-first / candidate-first','Gate'],compared)]
    robust=[]
    for scope in ['legacy32','independent32']:
        for arm in ('exact','wide'):
            v=summaries[scope]['timing'][arm]
            values=[float(row['saved_ms']) for row in rows(src/scope/'pairs.csv') if row['arm']==arm]
            robust.append([LABEL[scope],arm,f'{v["median_saved_ms"]:+.3f}',f'{(sum(values)-max(values))/(len(values)-1):+.3f}',
                           f'{v["early_saved_ms"]:+.3f}',f'{v["late_saved_ms"]:+.3f}'])
    output+=['## Sensitivity of the paired saving',table(['Fixture','Arm','Median ms/token','Mean omitting largest gain','Calls 2–64, ms/token','Calls 65–128, ms/token'],robust),
             'The column omitting the largest gain is a sensitivity calculation. All eight paired responses contributed to the frozen decision.']
    acc=[]
    for scope,z in summaries.items():
        for arm in ('stock','exact','wide'):
            a=z['numerics'][arm];n=a['native']
            acc.append([LABEL[scope],arm,a['distinct_positions_equal_stock'],129-len({v['position'] for v in n['failures']}),n.get('top1_matches','—'),f'{n["worst_kl"]:.6f}' if 'worst_kl' in n else '—',f'{n["mean_delta_nll"]:+.6f}' if 'mean_delta_nll' in n else '—'])
    output+=['## Full-logit agreement',table(['Fixture','Arm','Identical to stock /129','External gate /129','Top-1 agrees /129','Worst native KL, nats','Mean next-token ΔNLL'],acc),
             'Across each scope the second process set also checked every captured vector for bitwise repeatability. The agreement tables list the exact failing comparisons, logits with near ties, top-ten overlap and changes in actual next-token log probability. Every tested comparison used 128,256 entries, with no next-input target following the final capture.']
    altered=[]
    for scope in ['legacy32','independent32']:
        g=summaries[scope]['numerics']['wide']['stock']
        altered.append([LABEL[scope],g.get('top1_matches','—'),f'{g["worst_kl"]:.8f}' if 'worst_kl' in g else '—',
                        f'{g["worst_rms"]:.6f}' if 'worst_rms' in g else '—',f'{g["mean_delta_nll"]:+.6f}' if 'mean_delta_nll' in g else '—',
                        f'{g["worst_abs_delta_nll"]:.6f}' if 'worst_abs_delta_nll' in g else '—'])
    output+=['## Effect of regrouping on NNJava logits',table(['Fixture','Wide and stock top-1 agreement /129','Worst KL, nats','Worst logit RMS','Mean next-token ΔNLL','Largest absolute next-token ΔNLL'],altered)]
    nearest=rows(src/'independent32/close-positions.csv')
    for arm in ('stock','exact','wide'):
        close=[r for r in nearest if r['margin_le_0_1']=='True' and r['candidate']==arm]
        diagnosis.append([arm,len(close),sum(r['top1_agrees']=='1' for r in close),sum(r['verdict']=='PASS' for r in close)])
    output+=['## Independent passage',table(['Arm','Native margin ≤0.10','Top-1 agreement','Full precision gate passed'],diagnosis),
             'The independent text is a passage from The Adventures of Sherlock Holmes. Its longest exact continuation match in the preceding prefix spans five tokens. The capture includes the prefix endpoint and each advancing position. The native next-token margin and reference NLL use the vector after position p to score input ID p+1.']
    if any(matching.values()):output.append('Ordinary package and diagnostic graph output mismatches: '+str(matching))
    else:output.append('The same-graph and ordinary packaged captures reproduced all 129 positions for each route on the original 32K fixture.')
    output+=['## Candidate decisions',table(['Candidate','Original 32K','Independent 32K','4K control','Numerics','Complete-model decision'],[[a,*[('Pass' if v else 'Miss') for v in (g['speed']['legacy32'],g['speed']['independent32'],g['control4_no_regression'],all(g['numerical_gates'].values()),g['all_model_gates'])]] for a,g in gates.items()]),
             'The same-graph diagnostic uses both fresh JVMs and all six three-arm slot permutations per set. One session retains all weights, pages and the occupied prefix across its route changes. The ordinary public comparisons use independent processes because the two executable primitive JARs differ. Each timing arm receives an immediately preceding 128-call untimed warm response. Sampling and hashing run outside the timed requests.']
    (dest/'findings.md').write_text('\n\n'.join(output)+'\n')
    (dest/'decisions.json').write_text(json.dumps(dict(model_gates=gates,graph_mismatches=matching,stages=stages),indent=2)+'\n')
    return gates

def bundle():
    root=ROOT/'results'; dest=ROOT
    gates=review(src=root,dest=dest)
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)
        def cp(src,rel):
            to=p/rel;to.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(src,to)
        for n in ['model.py','results.py','review.py','verify_stage.py','protocol.md','Resident19.java','frozen.json','package-seal.json','ready.py','seal_packages.py','check_analysis.py','step19-ready.json','findings.md','decisions.json']:cp(ROOT/n,n)
        for f in (ROOT/'support').glob('*.py'):cp(f,'support/'+f.name)
        for scope in (d for d in root.iterdir() if d.is_dir()):
            for f in scope.iterdir():
                if f.is_file() and f.suffix in ['.csv','.json']:cp(f,'results/'+scope.name+'/'+f.name)
            for f in scope.glob('set-*/attempt-*/*'):
                if f.is_file() and f.suffix=='.json':cp(f,'results/'+str(f.relative_to(root)))
            for f in scope.glob('set-*/attempt-*/*/origins.csv'):cp(f,'results/'+str(f.relative_to(root)))
        for n in ['frozen.json','native-summary.json','native-vectors.csv','tokens-32768.csv','overlap.json']:
            f=Path('/private/tmp/step19-fixture')/n
            if f.exists():cp(f,'independent/'+n)
        for n in ['arms.json','flags.json','crossover.json','artifacts.json','provenance.json']:
            f=Path('/private/tmp/step19-kernels/v2')/n
            if f.exists():cp(f,'packages/'+n)
        manifest=p/'SHA256SUMS'
        manifest.write_text(''.join(f'{sha(f)}  {f.relative_to(p)}\n' for f in sorted(p.rglob('*')) if f.is_file() and f!=manifest))
        z=ROOT/'step19-model-review.zip'
        with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as out:
            for f in sorted(p.rglob('*')):
                if f.is_file():out.write(f,str(f.relative_to(p)))
        with zipfile.ZipFile(z) as zp:
            assert zp.testzip() is None
            for line in zp.read('SHA256SUMS').decode().splitlines():
                d,n=line.split('  ',1);assert hashlib.sha256(zp.read(n)).hexdigest()==d,n
        print('Review',z,z.stat().st_size,sha(z),'model gates',gates)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--src',type=Path);p.add_argument('--dest',type=Path);args=p.parse_args()
    if args.src:review(src=args.src,dest=args.dest)
    else:bundle()
