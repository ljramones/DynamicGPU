"""Write the review from frozen Stage 20 ledgers after final admission and hardware qualification."""
import csv,json
from pathlib import Path
from statistics import mean,median
R=Path(__file__).resolve().parents[1]
M=Path('/private/tmp/step20-model')
K=Path('/private/tmp/step20-kernels')
D=Path('/private/tmp/step20-depth')
repo=Path('/private/tmp/step20-handoff')
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def table(names,items):
    return '\n'.join(['| '+' | '.join(names)+' |','|'+'|'.join('---' for n in names)+'|',*['| '+' | '.join(str(v) for v in item)+' |' for item in items]])
def gate(v):return 'Pass' if v else 'Miss'
def fmt(x):return f'{x:.3f}'
def pm(x):return f'{x:+.3f}'
scopes=['legacy32','independent32','seam24']
labels=dict(legacy32='32K original',independent32='32K independent',seam24='24K independent')
selection=read(R/'results/selection.json')
qualified=selection['adopt24'] or selection['adopt32']
if selection['adopt24']!=selection['adopt32']:
    assert read(R/'results/final-routes.json')==dict.fromkeys(scopes,0)
data={s:read(M/'results'/s/'summary.json') for s in scopes}
depth=read(D/'findings.json')
adopt={s:(selection['adopt24'] if s=='seam24' else selection['adopt32']) for s in scopes}
phrases=[]
if selection['adopt32']:phrases.append('extend the Step 19 exact route from 32,896 to 33,280 visible keys')
if selection['adopt24']:phrases.append('enable exact attention at 24,575–24,702 visible keys')
out=['# Step 20 · Sustained decode on the M4 Max']
if qualified:
    source=selection['source']['sources']['exact']['revision']
    out.append('**Decision.** On the qualified 40-core M4 Max, '+ ' and '.join(phrases)+'. The selected runtime is commit `'+source[:8]+'`. The original shader, FP16 KV representation and precision contract are identical to Step 19.')
else:
    out.append('**Decision.** Retain Step 19’s qualified 32,769–32,896 route. The experimental extensions did not clear all predeclared admission and confirmation criteria.')
if not selection['adopt32']:
    out.append('Ordinary decode therefore resumes at 32,897 visible keys, call 129 after a 32,768-token prefix. The timing tables below show the tested extension and its confirmation before the release decision.')
out+=['## Complete advancing responses','The same resident Llama 3.1 8B Instruct Q4_K_M checkpoint produced all 128,256 FP32 logits on every call. Prefix preparation was measured separately. Model loading was outside the decode timer. The 32K workloads continue for 512 successive calls without truncating or resetting between windows. The 24K test starts at 24,574 occupied tokens and advances 128 calls across the 24,576-key boundary. Here “sustained” refers to one uninterrupted answer. These runs measured warmed inference.']
ts=[];wins=[];acc=[]
for scope,s in data.items():
    w=s['windows']['response']; ms=[w[a+'_ms'] for a in ['stock','exact','native']]
    ts.append([labels[scope],s['steps'],*[f'{1000/v:.2f}' for v in ms],f"{w['native_share']:.1%}",fmt(ms[1]-ms[2]/.9),f"{w['mean_saved_ms']*s['steps']:+.0f}",f"{w['blocks_ge_90']}/8"])
    bands=['1-128','129-256','257-384','385-512','129-512'] if s['steps']==512 else ['response']
    for band in bands:
        g=s['windows'][band];wins.append([labels[scope],band,fmt(g['stock_ms']),fmt(g['exact_ms']),fmt(g['native_ms']),pm(g['mean_saved_ms']),f"{g['wins']}/8",' / '.join(pm(v) for v in g['fork_saved_ms'])])
    a=s['numerics']['exact']
    acc.append([labels[scope],s['distinct_vectors'],len(s['exact_stock_failures']),len(s['replication_failures']),f"{a['native_passed']}/{a['positions']}",f"{a['top1']}/{a['positions']}",f"{a['worst_kl']:.6f}",f"{s['closest_margin']:.5f}"])
out+=[table(['Occupied prefix','Calls','Step 19 tok/s','Extended tok/s','llama.cpp tok/s','Extended / native','ms/token to 90%','Mean response ms saved','Blocks ≥90%'],ts),
      'Both NNJava packages use exact attention on the first 128 calls at 32K. All later windows compare the experimental selector with the deployed ordinary attention path. Each workload was timed in eight matched blocks across two fresh sets of three resident processes. Every measured response immediately followed a same-arm warm response. [Frozen complete-model protocol](evidence/benchmarks-1.15-step20/model/protocol.md)',
      table(['Fixture','Calls','Step 19 ms/token','Extended ms/token','Native ms/token','Paired ms saved/token','Wins','Means by fresh set'],wins),
      'The expanded 32K route required at least 7/8 wins over calls 129–512 on each prompt, a positive saving in each set, at least 6/8 wins and positive mean savings in each newly eligible window, and a positive mean saving for the full response. The first-window control permits a 1% pooled and 2% per-set slowdown. The 24K timing gate required 7/8 wins and positive savings in both sets. A range also needed to pass numerical, dispatch and conformance checks.']
prep=[]
for scope in scopes:
    prefix=rows(M/'results'/scope/'prefix.csv')
    values=[sorted(float(v['preparation_ns'])/1e9 for v in prefix if v['arm']==arm) for arm in ('stock','exact','native')]
    assert all(len(v)==2 for v in values)
    prep.append([labels[scope],*[' – '.join(f'{x:.1f}' for x in v) for v in values]])
out+=['For a fresh prompt, the caller must also prepare the prefix. These are the two observed prefix preparation times in seconds, shown as a range per arm. Prefix preparation was outside the decode comparison.',table(['Occupied prefix','Step 19 seconds','Extended seconds','llama.cpp seconds'],prep)]
gates=[]
for scope,s in data.items():
    gates.append([labels[scope],gate(s['extension_or_seam_gate']),', '.join(k+' '+gate(v) for k,v in s['per_new_window_gates'].items()) or '—',gate(s['unchanged_window_pass']) if s['steps']==512 else '—',gate(s['numerical_pass']),gate(s['model_admission'])])
out.append(table(['Fixture','New calls or 24K seam','New windows','First-window control','Numerics','Initial admission'],gates))
delta=[]
for scope in scopes[:2]:
    pairs=rows(M/'results'/scope/'pairs.csv');ix={(int(v['fork']),int(v['block']),v['band']):float(v['saved_ms']) for v in pairs}
    vals=[ix[f,b,'129-512']-ix[f,b,'1-128'] for f in (1,2) for b in range(1,5)]
    ctrl=data[scope]['windows']['1-128']
    delta.append([labels[scope],f"{(ctrl['pooled_ratio']-1)*100:+.2f}%",' / '.join(f'{(x-1)*100:+.2f}%' for x in ctrl['fork_ratios']),pm(mean(vals)),pm(mean(vals[:4]))+' / '+pm(mean(vals[4:])),f"{sum(x>0 for x in vals)}/8"])
out += ['As a secondary check, each paired tail saving was adjusted by the saving observed in that same response’s unchanged first window. Each percentage in the control columns is the change in mean latency versus Step 19.',table(['Fixture','First-window change','By process set','Adjusted tail saving ms/token','Adjusted by process set','Positive pairs'],delta)]
if selection['confirmations']:
    confirm=[];confirm_windows=[]
    for c in selection['confirmations']:
        a=c['summary'];band='response' if c['scope']=='seam24' else '129-512';w=a['windows'][band]
        pkg=Path(c['package']).parent.name
        if pkg=='step20-kernels':pkg='Both intervals'
        confirm.append([labels[c['scope']],pkg,f"{w['wins']}/4",pm(w['saved_ms']),f"{a['identical']}/{a['vectors']}",gate(c['accepted'])])
        for key in ['1-128','129-256','257-384','385-512','response']:
            if key in a['windows']:
                v=a['windows'][key]
                confirm_windows.append([labels[c['scope']],pkg,key,pm(v['saved_ms']),f"{v['wins']}/4"])
    out+=['## Fresh package confirmation','Each admitted range was rechecked with four new matched pairs and a newly opened stock/candidate runtime. The current Step 19 stock and all promoted package captures were checked at every position. Timing required positive mean savings and at least three wins. Every new 32K window had to retain a positive mean saving.',table(['Fixture','Package','New wins','Saving ms/token','Identical vectors','Gate'],confirm)]
    out.append(table(['Fixture','Package','Calls','Paired ms saved/token','Wins'],confirm_windows))
    if not selection['adopt32']:
        out.append('The combined 32K rule required independent confirmation on both prompts. On the original prompt, the candidate saved only 0.041 ms/token over calls 129–512, won two of four pairs, and cost 0.290 ms/token over the complete 512 calls. Its unchanged first window slowed by 1.284 ms/token, and calls 257–384 slowed by 0.480 ms/token. The four-pair data do not identify why timings moved. A follow-up can vary just the selector inside one resident JVM, reuse the weights and KV buffers, restore the same prefix, and alternate complete 512-call trajectories. This would test whether the late-call saving persists when both routes share a process.')
out+=['## Output agreement and live dispatches',table(['Fixture','Positions per capture','Stock vs candidate failures across sets','Repeatability failures','Native contract','Native top one','Worst native KL','Closest native margin'],acc),'The independent 512-token continuation shares a longest span of six tokens with its occupied prefix. The original 512-token continuation already occurs in full at offset 1,837. At independent position 33,048, native ranked token 439 first by a margin of 0.00501. Stock and candidate both ranked token 832 first. KL was 0.000390 and the frozen native agreement criteria passed. Every candidate capture used the frozen sequence. The normal API returned all logits, and the compact evidence contains per-position hashes, native KL, RMS error, largest absolute error and top-token decisions. [Fixture token ledgers](evidence/benchmarks-1.15-step20/model/fixtures)']
geometry=[];qrows=[]
for scope in scopes:
    s=read(R/'results'/('routes-'+scope)/'summary.json')
    for arm,a in s['checks'].items():
        qrows.append([labels[scope],arm,a['vectors'],a['exact_dispatches'],a['ordinary_dispatches']])
    cand=rows(next((R/'results'/('routes-'+scope)).glob('attempt-*/exact.csv')))
    for v in cand:
        keys=int(v['visible_keys'])
        if keys in ([32769,32896,32897,33024,33025,33280] if scope=='legacy32' else [24575,24576,24577,24702] if scope=='seam24' else []):
            geometry.append([keys,v['split_keys'],v['partitions'],v['workgroups_per_layer']])
out+=['An instrumented Metal bridge tagged the compiled function when its pipeline was created. On each live dispatch it checked the bound pipeline, command label, FP16 geometry, visible key count, split parameters and workgroup grid. Each output hash had to match the ordinary packaged capture. Auditing ran outside timing.',table(['Fixture','Package','Full vectors checked','Exact dispatches','Ordinary dispatches'],qrows),table(['Visible keys','Keys/split','Splits/KV head','Workgroups/layer'],sorted(geometry)),'Both sides of 33,024/33,025 use 256-key partitions. A new partition changes the grid from 129 to 130 splits per KV head. The number of KV heads is eight.']
if selection['adopt32']!=selection['adopt24']:
    selected_routes=[]
    for scope in scopes:
        a=read(R/'results'/('final-routes-'+scope)/'summary.json')['checks']['exact']
        selected_routes.append([labels[scope],a['vectors'],a['exact_dispatches'],a['ordinary_dispatches']])
    out+=['The narrower package was traced separately after its own timing confirmation and conformance runs.',table(['Selected package fixture','Full vectors checked','Exact dispatches','Ordinary dispatches'],selected_routes)]
iso=read(K/'results/isolated/summary.json');re=read(K/'results/replay/summary.json')
out.append(f"The isolated check compared {sum(x['bitwise_values'] for x in iso['parity']):,} FP16 outputs per package with an independent FP64 reference and stock, using linear and fragmented physical pages across two seeds. The replay test covered {re['public_replay_comparisons']} public recording comparisons and {re['raw_replay_mutations']} raw dispatch parameter mutations. [Isolated and replay evidence](evidence/benchmarks-1.15-step20/kernels/results)")
out+=['## 4K-only and mixed-depth schedules','Both schedules used the deployed Step 19 package and matched full-vocabulary 128-token responses. Eight 4K blocks per condition were collected across two fresh period sets in reversed order.',table(['Schedule','Occupied context','NNJava tok/s','llama.cpp tok/s','Native share','Wall gap ms/token','ms/token to 90%'],[[x['schedule'],x['depth'],f"{x['nnjava_tps']:.2f}",f"{x['llama_tps']:.2f}",f"{x['nnjava_share']:.1%}",fmt(x['gap_ms']),fmt(x['remaining_ms_90'])] for x in depth['ordinary']]),'The sparse role profiles and their ordinary timing brackets are reported separately. Only comparable groups with sufficient sampling can support a candidate for a future 4K trial. [4K timings, profiles and role-level findings](evidence/benchmarks-1.15-step20/depth/findings.md)']
out+=[table(['4K mathematical group','NNJava GPU ms/token','llama.cpp GPU ms/token','NNJava excess ms/token','Comparable scope'],[[x['role'],fmt(float(x['nnjava_ms'])),fmt(float(x['llama_ms'])),pm(float(x['delta_ms'])),x['scope']] for x in rows(D/'matched-roles.csv') if x['admitted']=='True']),
      'Both engines slowed in both fresh mixed-depth comparisons. The change in their relative gap reversed sign across those comparisons. The first 4K-only period reported nominal thermal state and the three later periods reported fair. The schedule, run order and hardware history cannot be separated with these two sets.',
      'For the next 4K trial, compare the main attention dispatch and combine at 4,097–4,224 visible keys, then test one change using 4K-only complete responses. The matched profiles put attention at 3.024 ms/token for NNJava and 1.759 for llama.cpp, a 1.265 ms difference across 32 layers. The main dispatch accounted for 1.073 ms of that difference (2.691 versus 1.619 ms/token) and combine accounted for 0.192 ms. A 10% reduction in NNJava’s attention time would be about 0.30 ms/token if it reaches the caller.']
opt=read(R/'results/optional-index.json')
if opt['screened']:
    q=read(Path('/private/tmp/step20-page/result.json'))
    out.append('## Constant page indexing')
    if q['status']=='compiler-equivalent':out.append('The compiler-equivalence check closed the constant-64 page-addressing experiment. See the generated output and archived comparison. [Page-index screen](evidence/benchmarks-1.15-step20/page-index/findings.md)')
    elif q['status']=='complete':out.append(('The literal 64-token page-index candidate passed the isolated speed screen.' if q['screen_pass'] else 'The literal 64-token page-index candidate missed the isolated speed threshold. The retained route uses the existing address calculation.')+' The screen compared otherwise identical exact shaders on two linear and two fragmented caches. It required at least 3% median savings and 10 of 12 paired wins on each page map. [Page-index measurements and compiler evidence](evidence/benchmarks-1.15-step20/page-index/findings.md)')
else:
    out+=['## Constant page indexing','The conditional 64-token page-index experiment depended on confirmation of the expanded 32K selector. The original prompt missed that condition, so the experiment ended before GPU compilation or timing.']
out+=['## Validation and evidence','Every GPU job held the shared hardware lock. The first original-prompt attempt exited before timing because its thermal logger was missing. The helper was restored, and the run was restarted from fresh processes. Both attempts and their exit codes are archived. The combined candidate passed portable, Metal, MoltenVK, lavapipe and cross-backend conformance. Where a subset was selected, its own source revision also required all five profiles. Performance figures apply to the tested Llama 3.1 8B Instruct Q4_K_M checkpoint, 40-core M4 Max and specified inputs. The evidence contains package seals, raw per-call timing ledgers, source patches, replay receipts and the individual conformance exit codes. [Evidence manifest](evidence/benchmarks-1.15-step20/SHA256SUMS)']
if qualified:
    verified=read(K/'results/verified-selection.json')
    assert verified['source_revision']==source
    out.append('The selected primitives JAR has SHA-256 `'+verified['jar_sha256']+'`. Its selector class matched the Maven build of the qualified source byte for byte. [Package and individual test receipts](evidence/benchmarks-1.15-step20/kernels/results/verified-selection.json)')
    counts=[]
    for profile in ['portable','metal','moltenvk','lavapipe','cross']:
        checks=verified['profiles'][profile]['reported']
        counts.append([profile,checks['tests'],checks['skipped'],checks['failures'],checks['errors']])
    out.append(table(['Selected-source suite','Reported tests','Skipped by profile','Failures','Errors'],counts))
out += ['To recompute the comparisons, use the eight paired blocks in each fixture’s `pairs.csv` and the four fresh pairs in each confirmation attempt. Positive paired savings mean that the candidate finished sooner. The order, complete wall time and all per-call durations are available alongside the full-vector hashes. The local raw archive includes each underlying FP32 vector and native timing log. [Initial model runs](evidence/benchmarks-1.15-step20/model/results) · [Fresh confirmations](evidence/benchmarks-1.15-step20/model/confirmations) · [Selection and package provenance](evidence/benchmarks-1.15-step20/runs/selection.json)']
(repo/'docs/benchmarks-1.15-step20.md').write_text('\n\n'.join(out)+'\n')
