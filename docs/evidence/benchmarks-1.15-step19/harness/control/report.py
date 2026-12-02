"""Assemble the Step 19 technical report from verified whole-response ledgers and separate Metal traces."""
import csv
import json
from pathlib import Path
from statistics import mean,median
from diagnostics import section,table

r=Path(__file__).resolve().parents[1];m=Path('/private/tmp/step19-model')
d=Path('/private/tmp/step19-handoff/docs')
def read(p):return json.loads(p.read_text())
def records(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def status(ok):return 'Pass' if ok else 'Miss'
if not (r/'results/release-check.json').is_file():raise SystemExit('Final release-package decision is still pending')
names={'legacy32':'32K original','independent32':'32K independent','control4':'4K original','resident32':'32K original, one resident graph','control4-repeat':'4K independent process repeat'}
stage=lambda s:read(m/'results'/s/'summary.json')
scopes=['legacy32','independent32','control4','resident32']
if (m/'results/control4-repeat/summary.json').is_file():scopes.append('control4-repeat')
model=read(m/'decisions.json')['model_gates']
rc_p=m/'rc-results/confirmation.json'
rc=read(rc_p) if rc_p.is_file() else None
qual=Path('/private/tmp/step19-kernels/qualification')
profiles=['portable','metal','moltenvk','lavapipe','cross']
quals={}
for arm in ['exact','wide','exact-rc']:
    if not (qual/arm/'profile-exits.json').exists():continue
    quals[arm]={}
    for name in profiles:
        receipts=sorted((qual/arm/'conformance'/name).glob('*/result.json'),key=lambda p:int(p.parent.name))
        if not receipts:raise ValueError((arm,name,'no receipt'))
        a=read(receipts[-1]);quals[arm][name]=a
adopt=bool(model['exact']['all_model_gates'] and rc and rc['accepted'] and 'exact-rc' in quals and all(q['passed'] for q in quals['exact-rc'].values()))
out=['# Step 19 · Long-context attention on the 40-core M4 Max','**Decision.** '+('Adopt the exact 256-key full-partition specialization in the qualified Metal decode path.' if adopt else 'Retain the combined Step 18 package for production. The exact 256-key candidate did not clear every promotion gate.')+' The 512-key route won three of eight pairs on the original prompt and missed the timing gate. It remains experimental.','## Packaged decode on the real checkpoint','Each cell uses wall time through the final full-vocabulary readback on a 128-token response. Model load and prefix preparation were timed separately. The control uses the Step 18 specialized down and K/V projections and batched RoPE checks. Native is the pinned llama.cpp Metal build. All measurements used the same Llama 3.1 8B Instruct Q4_K_M checkpoint on this 40-core M4 Max.']
ts=[];pairs=[];accuracy=[]
for scope in scopes:
    s=stage(scope);base=s['arms'].get('native')
    for name,arm in s['arms'].items():
        share=f"{arm['tok_s']/base['tok_s']:.1%}" if base and name!='native' else '—'
        remaining=f"{(arm['ms_token']-base['ms_token']/.90):+.3f}" if base and name!='native' else '—'
        ts.append([names[scope],name,f"{arm['ms_token']:.3f}",f"{arm['tok_s']:.2f}",share,remaining])
    for name in ['exact','wide']:
        t=s['timing'][name];n=s['numerics'][name]
        gate=t.get('no_regression_gate',t.get('speed_gate'))
        pairs.append([names[scope],name,f"{t['mean_saved_ms']:+.3f}",f"{t['wins']}/{t['pairs']}",' / '.join(f'{x:+.3f}' for x in t['fork_saved_ms']),status(gate) if gate is not None else 'Diagnostic'])
    for name in ['stock','exact','wide']:
        n=s['numerics'][name];a=n['native']
        fail=len(set(f['position'] for f in a['failures']))
        accuracy.append([names[scope],name,n['distinct_positions_equal_stock'],f"{129-fail}/129",a.get('top1_matches','—'),f"{a['worst_kl']:.5f}"])
out.extend([table(['Fixture','Arm','ms/token','tok/s','Native throughput share','ms/token above 90% budget'],ts),'A negative last-column value means the arm exceeded 90% of its contemporaneous native control. Hardware clock and workload history vary across fresh sets. The paired wall time is the primary measurement.','## Paired effects and admission',table(['Fixture','Arm','Mean ms saved/token','Response wins','Fresh-set mean savings in ms','Timing gate'],pairs),'The ordinary-package gate required at least seven wins in eight response pairs on **each** 32K prompt and positive mean savings in both fresh process sets. At 4K the permitted slowdown was 1% pooled and 2% in either fresh set. The separate single-graph experiment reused the same allocations, page pool and model while changing only the route. Its complete-response comparisons are diagnostic. See the frozen protocol for the balanced orders and 4K repeat provision. [Complete-model protocol](evidence/benchmarks-1.15-step19/model/protocol.md)','## Numerical qualification',table(['Fixture','Arm','Bit-identical to stock /129','Native checks passed','Native top-one matches /129','Largest native KL (nats)'],accuracy),'Each input sequence was teacher-forced. The evidence pins the checkpoint by SHA-256. Every position produced 128,256 FP32 logits. Gates required finite values, RMS error ≤0.15, maximum absolute error ≤1, KL ≤0.01 and reciprocal top-one-in-five. Exact also required bitwise equality to stock. The ledger records each stock/native discrepancy and each candidate/native discrepancy separately. [Per-position agreement and close-margin ledgers](evidence/benchmarks-1.15-step19/model/results/independent32)','The independent fixture used a text passage frozen before candidate measurement. Its 128-token continuation has at most five consecutive token IDs in common with its prefix. llama.cpp predicted 65 of those tokens. Three native positions had top-two margins below 0.1. The original prompt repeated the continuation in its prefix. [Fixture and independent native oracle](evidence/benchmarks-1.15-step19/fixture/findings.md)'])
ss=stage('independent32')
cs=records(m/'results/independent32/close-positions.csv')
out.append(table(['Position','Comparison','Native margin','Same top one','KL (nats)'],[[x['position'],x['candidate'],f"{float(x['ref_top1_margin']):.5f}",x['top1_agrees'],f"{float(x['kl_ref_candidate_nats']):.6f}"] for x in cs if x['margin_le_0_1']=='True']))
out.append(section(r))
out+=['## Package and conformance','The stock control was built with NNJava `2438b75`. The exact experiment retained 256 visible keys per split. Its complete partitions retain the original sum order and the partially filled partition uses the stock checks. The 512-key experiment retained the same KV data and shader math for each chunk, with fewer partials and a different final grouping. From 32,769 to 32,896 visible keys this gives 129 versus 65 splits per KV head, or 1,032 versus 520 main-dispatch workgroups. The logical FP16 KV payload across 32 layers averages 4.303 GB/token. Hardware memory-transfer counters were not collected.','The qualified selector is scoped to native Metal on a 40-core Apple M4 Max, 32 query heads, eight KV heads, dimension 128, one query, FP16 output, causal attention, the standard scale and 64-token paged storage, without an explicit lengths buffer. The measured range is 32,769–32,896 visible keys. It covers the first 128 successive calls after the 32,768-token prefix. The following call at 32,897 and the 4K control use stock.','A source review found that the two experimental selectors consulted the current reproducibility scope during encoding. The exact release candidate captures that setting when the primitive is created, as specified by `KitOptions`. The package records verify that its shader binaries and parameter bindings match the timed version. Only `AttentionF16.class` changed in its primitives JAR. The CPU regression fails on the experimental JAR and passes on the release candidate. The wide prototype also changes the partial-buffer capacity visible to callers replaying a mutable raw recording.']
if rc:
    rc_rows=records(m/'rc-results/confirmation.csv')
    out.extend(['The final exact package used commit `fcc9bd60`. Ordinary package verification checked the chosen pipeline and full vectors on all three fixtures. On each 32K prompt, it also required a positive mean saving and at least three wins in four newly paired trajectories.',table(['Fixture','Bitwise vectors matched','Route check','Fresh RC wins/pairs','Mean ms/token saved','Confirmation'],[[x['fixture'],x['bitwise_matches']+'/'+x['compared_vectors'],x['route_gate'],f"{x['wins']}/{x['pairs']}" if int(x['pairs']) else '—',f"{float(x['mean_ms_saved']):+.3f}" if int(x['pairs']) else '—',x['gate']] for x in rc_rows])])
else:out.append('The experimental admission gate closed before a release-package hardware confirmation was due. The prepared creation-time scope fix has CPU coverage.')
out.append(table(['Suite','Exact experiment','Wide experiment']+(['Exact release candidate'] if 'exact-rc' in quals else []),[[k]+[status(quals[arm][k]['passed'])+' ('+str(quals[arm][k]['reported']['tests'])+' reported)' for arm in quals] for k in profiles]))
if adopt:
    original=stage('legacy32'); independent=stage('independent32')
    msg='In the eight-pair comparisons, exact 256 saved {:.0f} ms on the original 128-token response and {:.0f} ms on the independent one. The separate final-package confirmations saved {:.0f} and {:.0f} ms respectively. The paired runs reached {:.1%} and {:.1%} of the contemporaneous native throughput. These percentages apply to the real checkpoint, prompts and occupied context depths tested here.'.format(
        original['timing']['exact']['mean_saved_ms']*128,independent['timing']['exact']['mean_saved_ms']*128,
        float(rc['fixtures']['legacy32']['mean_ms_saved'])*128,float(rc['fixtures']['independent32']['mean_ms_saved'])*128,
        original['arms']['exact']['tok_s']/original['arms']['native']['tok_s'], independent['arms']['exact']['tok_s']/independent['arms']['native']['tok_s'])
    out.insert(2,msg)
    out+=['## Next measurement','Qualify the next 128-token window beyond visible key 32,896, then a second occupied depth on opposite sides of a 256-key boundary. Keep the real-checkpoint logits, fragmented-page control and the same paired caller timings. This would establish whether the exact fast path can serve a wider range. The 4K result is a separate performance question.']
out.append('The exclusive GPU lock serialized the native fixture capture, isolated tests, model timings, traces, replay checks and conformance suites. The compact packet contains the per-position metrics, output hashes, paired timings, fixture provenance, source patches and checked exit statuses. The local raw archive contains the full logits and conformance logs. [Evidence manifest](evidence/benchmarks-1.15-step19/SHA256SUMS)')
(d/'benchmarks-1.15-step19.md').write_text('\n\n'.join(out)+'\n')
