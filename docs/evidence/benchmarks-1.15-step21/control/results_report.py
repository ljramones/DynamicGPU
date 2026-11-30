"""Render Step 21 from the selected package, response ledgers and live dispatch receipts."""
import csv
import json
from pathlib import Path
from statistics import mean, median
R=Path('/private/tmp/step21')
L=Path('/private/tmp/step21-long')
S=Path('/private/tmp/step21-short')
K=Path('/private/tmp/step21-kernels')
H=Path('/private/tmp/step21-handoff')
NAME='benchmarks-1.15-step21'
E='evidence/'+NAME+'/'
def read(p):return json.loads(p.read_text())
def csvrows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def mdtable(names,vals):
    return '\n'.join(['| '+' | '.join(names)+' |','|'+'|'.join('---' for n in names)+'|',*['| '+' | '.join(map(str,row))+' |' for row in vals]])
def ms(x):return f'{x:.3f}'
def signed(x):return f'{x:+.3f}'
def tps(x):return f'{x:.2f}'
def yes(x):return 'Pass' if x else 'Miss'
def scope(x):return {'legacy32':'Original','independent32':'Independent'}[x]
def label(x):return {'exact4':'Exact, four heads','group4':'Two heads per workgroup','stock':'Step 20','only4':'4K exact','two4':'4K two-head','twoBoth':'4K two-head + late 32K','only32':'Late 32K','both':'4K exact + late 32K'}[x]
def primary():
    return [(n,read(S/'results'/n/'summary.json')) for n in ['exact4','group4'] if (S/'results'/n/'summary.json').exists()]
def lower_sets():
    return [(p.parent.name.removeprefix('mixed-'),read(p)) for p in sorted((S/'results').glob('mixed-*/summary.json'))]
def render():
    selected=read(R/'results/selection.json');pkg=selected['package'];lo=selected['short4'];hi=selected['long32']
    provenance=read(K/'packages'/pkg/'provenance.json');rev=provenance['sources']['exact']['revision']
    profile=read(K/'qualification'/pkg/'verified.json')
    assert profile['source']==rev
    text=['# Step 21 · Exact attention at 4K and continuous 32K decode',
        '**Decision.** '+('The selected M4 Max runtime is `'+rev[:8]+'`. ' if pkg!='stock' else 'Retain the Step 20 runtime `e07420a8`. ')
        +({'exact4':'Use the existing exact 256-key shader at 4,097–4,224 visible keys. ', 'group4':'Use the two-query-head workgroup kernel at 4,097–4,224 visible keys. ',None:'Use ordinary attention at 4,097–4,224 visible keys. '}[lo])
        +('Use exact 256-key partitions through 33,280 visible keys after a 32,768-token prefix. ' if hi else 'After a 32,768-token prefix, use exact attention for calls 1–128 and return to ordinary attention on call 129. ')
        +'The qualified 24,575–24,702 interval carries forward. The scope is the 40-core M4 Max, the existing FP16 paged causal GQA configuration and the tested Llama 3.1 8B Instruct Q4_K_M checkpoint.',
        'The matched jobs used resident weights, all 32 physical layers, identical token IDs, advancing KV state and all 128,256 FP32 logits per call. Each timed trajectory immediately followed a full warm trajectory on the same route. Prefix preparation, instrumentation, file output and checking page IDs took place outside timing. [Predeclared run](%splan.md)'%E,
        '## 4K through the normal Java caller']
    rr=[]
    for name,s in primary():
        g=s['timings']['4096'];p=g['tps'];d=g['mean_saved_ms']
        rr.append([label(name),tps(p['stock']),tps(p['candidate']),tps(p['native']),f"{g['native_share']:.1%}",signed(d),f'{128*d:+.1f}',f"{g['wins']}/{g['pairs']}",' / '.join(signed(v) for v in g['fork_savings']),yes(s['passed'])])
    text+=[mdtable(['4K-only candidate','Stock tok/s','Candidate tok/s','llama.cpp tok/s','Candidate/native','ms/token saved','ms/128 calls saved','Pair wins','Means by fresh JVM','Initial gate'],rr),
        'The 4K-only gate required at least seven of eight faster complete responses and positive mean savings in both JVMs. Physical page order and full logits had to match. The independent matched native control provides a throughput reference for each run. [4K-only and mixed-depth evidence](%sshort/findings.md)'%E]
    lower=[]
    for name,s in lower_sets():
        for dep in ('4096','32768'):
            g=s['timings'][dep];p=g['tps'];n=g['ms']
            lower.append([label(name),dep,tps(p['stock']),tps(p['candidate']),tps(p['native']),f"{g['native_share']:.1%}",signed(g['mean_saved_ms']),f"{g['wins']}/{g['pairs']}",yes(s['passed']) if dep=='4096' else 'Control'])
    if lower:
        text+=['The clean mixed-depth confirmation used four matched public responses per depth, in six separately resident Java/native arms. The 32K continuation contains 128 calls; stock and candidate take Step 20’s existing 32K route over this entire control.',mdtable(['Clean package','Occupied keys','Stock tok/s','Candidate tok/s','Native tok/s','Candidate/native','ms/token saved','Wins','4K confirmation'],lower)]
    text.append('The exact shader can skip bounds checks over 16 complete 256-key partitions throughout 4,097–4,224. The seventeenth partition contains 1–128 keys. At 4,096, stock uses 32 splits of 128 keys. Prefix preparation and kernel timings are reported independently from decode latency.')
    screen=[]
    for name,s in primary():
        probe=read(K/'results'/name/'summary.json')
        for v in probe['timings']:
            screen.append([label(name),v['layout'],v['mode'],f"{v['wins']}/{v['pairs']}",ms(v['median_gpu_ratio']),ms(v['median_main_ratio']) if 'median_main_ratio' in v else '—',ms(v['median_combine_ratio']) if 'median_combine_ratio' in v else '—'])
        num=sum(v['values'] for v in probe['parity'])
        text.append(f"{label(name)} compared {num:,} FP16 outputs per arm across two seeds and linear and fragmented page maps. The isolated fixtures cover both interval boundaries and were checked against an independent CPU reference. Mutable recording tests covered public outputs and raw dispatch parameters.")
    text.append(mdtable(['Isolated candidate','Page map','Timing mode','GPU wins','Candidate/stock GPU','Main ratio','Combine ratio'],screen))
    if not (S/'results/group4/summary.json').is_file():
        text.append('The exact 4K route cleared its initial and packaged gates. The conditional two-head workgroup experiment stayed unmeasured.')
    text+=['## 32K in one resident model','Both prompts used one model, one session and both warmed pipelines per JVM. Each prompt ran four blocks in each of two fresh JVMs. Each block contained one real pair and one blinded stock/stock pair in balanced order. The primary endpoint was unadjusted time over calls 129–512. Both settings used the existing exact shader for calls 1–128. Each observation below is a paired response; individual tokens are not independent trials. [Frozen 32K protocol and blinded pair schedule](%slong/protocol.md)'%E]
    time_rows=[];controls=[];accuracy=[]
    for f in ['legacy32','independent32']:
        s=read(L/'results'/f/'summary.json')
        for band in ['1-128','129-256','257-384','385-512','129-512','response']:
            v=s['windows'][band];c=s['sham'][band];net=s['real_minus_sham'][band]
            time_rows.append([scope(f),band,ms(v['stock_ms']),ms(v['exact_ms']),signed(v['mean_saved_ms']),f"{v['wins']}/8",' / '.join(signed(y) for y in v['fork_saved_ms']),ms(c['median_abs_ms']),signed(net['net_mean_ms'])])
        w=s['windows']['129-512'];c=s['sham']['129-512'];net=s['real_minus_sham']['129-512']
        controls.append([scope(f),yes(s['model_admission']),', '.join(k for k,v in s['gates'].items() if not v) or 'All passed',tps(s['windows']['response']['stock_tps']),tps(s['windows']['response']['exact_tps']),signed(c['signed_mean_ms']),ms(c['max_abs_ms']),f"{net['net_wins']}/8",f"{net['randomization_p']:.3f}"])
        accuracy.append([scope(f),s['identical'],s['checked'],yes(s['matched_pages'])])
    text+=[mdtable(['Prompt','Calls','Stock ms/token','Extended ms/token','ms/token saved','Pair wins','Mean by JVM','Sham median absolute ms','Real minus sham ms'],time_rows),mdtable(['Prompt','Primary','Timing criteria missed','Stock tok/s, 512 calls','Extended tok/s, 512 calls','Sham signed mean, tail','Sham max absolute, tail','Net positive, tail','Randomization p, tail'],controls),
        'The secondary real-minus-sham statistic subtracts the signed same-block stock/stock difference. The one-sided randomization calculation uses the 36 assignments preserving the real-first balance within both JVMs. The independent native logit criteria are inherited through the frozen Step 20 vectors. The 512-call A/B study used no fresh llama.cpp process.']
    confirm=[]
    for f in ['legacy32','independent32']:
        for path in sorted((L/'confirmations'/f).glob('attempt-*/summary.json')):
            a=read(path);v=a['windows']['129-512'];g=a['windows']['response']
            confirm.append([scope(f),label(Path(a['inputs']['package']).name),f"{v['wins']}/4",signed(v['saved_ms']),signed(g['saved_ms']),f"{a['identical']}/{a['vectors']}",yes(a['accepted'])])
    if confirm:text+=['Fresh, separately packaged 32K confirmations',mdtable(['Prompt','Clean package','Tail wins','Tail ms saved','Whole ms/token saved','Frozen vectors','Gate'],confirm)]
    else:text.append('The two-prompt timing gate governs fresh 32K package confirmation. At least one prompt missed that gate, so the long-context extension did not advance to a new package.')
    text+=['## Numerical and dispatch checks',mdtable(['32K primary','Full stock-matching logits','Captured vectors','Physical page maps'],accuracy),
        'Each 512-token trajectory added eight 64-token physical pages. The harness checked the ordered page maps outside timing, including each append in untimed captures. At 32K, all candidates were scored against the frozen stock vectors; both stock and the frozen native comparison include the previously documented near tie at position 33,048. [Independent reconstruction of timing and output ledgers](%slong/findings.md)'%E]
    traces=[]
    for path in sorted((R/'results/dispatch').glob('*/summary.json')):
        s=read(path)
        for a in s['passes']:
            traces.append([s['fixture'],s['package'],a['mode'],a['vectors'],a['ordinary'],a['exact'],a['head2'],a['combine']])
    text+=['The Metal bridge in untimed runs checked the compiled entry point, command label, parameter block, grid, thread count and every output hash. Mode 0 is the deployed rule, 1 enables exact at 4K, 2 enables exact in late 32K, 4 selects the two-head experiment, and −1 uses an unmodified clean package. Rows in execution order within a fixture also show the switch back to stock. [Native instrumentation and checks](%sdispatch/run.py)'%E,mdtable(['Fixture','Package','Mode','Full vectors','Ordinary','Exact','Two-head','Combine'],traces)]
    if pkg=='stock':
        text.append('The retained package is byte-identical to e07420a8. Step 21 reverified the five qualification receipts and build bytes from Step 20.')
    else:
        text.append('All five conformance profiles ran on the selected clean revision. Its changed packaged runtime and kernel entries match the corresponding Maven build byte for byte.')
    pr=[]
    for key in ['portable','metal','moltenvk','lavapipe','cross']:
        q=profile['profiles'][key]['reported'];pr.append([key,q['tests'],q['skipped'],q['errors'],q['failures']])
    text+= [mdtable(['Profile','Reported','Skipped by profile','Errors','Failures'],pr),'## Reproduction and interpretation',
        'The compact evidence includes token-level durations, pair schedules, environment and package seals, diagnostics and SHA-256 manifests. The full local archive retains vectors, physical-page records, transcripts and package artifacts. [Complete evidence manifest](%sSHA256SUMS) · [Hardware job timeline](%sruns/job-timeline.csv)'%(E,E)]
    if (R/'deviations.md').is_file():text.append((R/'deviations.md').read_text().strip())
    if (R/'interpretation.md').is_file():text.insert(text.index('## Reproduction and interpretation'),(R/'interpretation.md').read_text().strip())
    (H/'docs'/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')
if __name__=='__main__':render()
