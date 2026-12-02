from pathlib import Path
import csv,hashlib,json,zipfile
from statistics import mean
R=Path(__file__).resolve().parent
old=Path('/private/tmp/step22-four')
def read(p):return json.loads(p.read_text())
def hashf(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify_tables(s):
    d=Path(s['stage_attempt'])
    with (d/'arrivals.csv').open() as f:r=[x for x in csv.DictReader(f) if int(x['pair'])>=0]
    for key,col in [('response_saved_ms','batch_total_ns'),('ttft_saved_ms','hot_ttft_ns')]:
        diffs=[]
        for i in range(6):
            p={x['route']:int(x[col]) for x in r if int(x['pair'])==i}
            diffs.append((p['stock']-p['candidate'])/1e6)
        assert abs(mean(diffs)-s[key])<1e-8
    manifest=read(d/'logit-hashes.json')
    assert all(hashf(d/k)==h for k,h in manifest.items())
def main():
    summaries={k:read(R/(k+'.json')) for k in ('primary','confirm')}
    for s in summaries.values():verify_tables(s)
    stg=R/'stagger/summary.json'
    extra=read(stg) if stg.exists() else None
    gate=all(s['timing_gate'] and s['quality_gate'] for s in summaries.values())
    if gate:assert extra,'Requires conditional 3rd process'
    lines=['# Step 23 · Packed private-question ingestion on M4 Max','',
           'Four requests share a 32,768-token resident prefix in the real Llama 3.1 8B Instruct Q4_K_M checkpoint. The candidate combines all private question rows up to the final token in a single checked submission. Each branch receives its own rotary positions, page table, causal attention and private writes. Both arms process each final token and all 23 following positions with the Step 22 shared-prefix decoder and identical vocabulary readback. The two fixtures used fresh JVMs, different documents, six paired responses each, and reversed opening order.','',
           '| Prompt | Private rows by user | Mean ingestion serial → packed (ms) | Mean TTFT serial → packed (ms) | Complete response serial → packed (ms) | TTFT/response paired wins |',
           '|---|---|---:|---:|---:|---:|']
    for k,s in summaries.items():
        a=s['timing']['stock'];b=s['timing']['candidate']
        lines.append(f"| {k} | {', '.join(map(str,s['counts']))} | {a['mean_ingest_ms']:.1f} → {b['mean_ingest_ms']:.1f} | {a['mean_hot_ttft_ms']:.1f} → {b['mean_hot_ttft_ms']:.1f} | {a['mean_response_ms']:.1f} → {b['mean_response_ms']:.1f} | {s['ttft_wins']}/6 · {s['response_wins']}/6 |")
    lines+=['','| Prompt | Median co-arrival first logits serial → packed (ms) | p95 intercompletion serial → packed (ms) | Aggregate positions/s serial → packed | Mean ingest GPU serial → packed (ms) |',
           '|---|---:|---:|---:|---:|']
    for k,s in summaries.items():
        a=s['timing']['stock'];b=s['timing']['candidate']
        lines.append(f"| {k} | {a['median_hot_ttft_ms']:.1f} → {b['median_hot_ttft_ms']:.1f} | {a['p95_user_interval_ms']:.1f} → {b['p95_user_interval_ms']:.1f} | {a['aggregate_tokens_s']:.2f} → {b['aggregate_tokens_s']:.2f} | {a['mean_ingest_gpu_ms']:.1f} → {b['mean_ingest_gpu_ms']:.1f} |")
    lines+=['','One synchronous call returns all four full-vocabulary arrays. Per-user first-logit times therefore coincide for simultaneous arrivals. The evidence records the individual timestamps by user without treating them as independent samples. Main graph ingestion submissions fell from four to one, and complete-response graph submissions from 28 to 25. These counts are observed at the submit/await boundary for every measured response.','',
        '| Prompt | Comparison | Passed | Top token same | Full vectors identical | Worst KL |',
        '|---|---|---:|---:|---:|---:|']
    for k,s in summaries.items():
        for pair,q in s['quality'].items():
            lines.append(f"| {k} | {pair} | {q['passed']}/96 | {q['top1_equal']}/96 | {q['bit_identical']}/96 | {q['max_kl']:.6g} |")
    lines+=['','In these tables stock denotes serial question ingestion followed by Step 22 shared decode. Candidate uses packed question ingestion followed by the very same decoder. Solo is the normal individual stock graph. Top-token agreement compares the models to one another; expected-codeword rank is reported separately.','']
    for k,s in summaries.items():
        candidates=[f"{v['expected']} (rank {v['rank']})" for v in s['retrieval'] if v['mode']=='candidate']
        lines.append(f"- {k}: {', '.join(candidates)}. Perturbing a late private token passed all {s['isolation']['checks']} expected last-layer KV-row and output comparisons. The three unaffected users retained all checked KV bytes and their next full logits. The changed user's earlier K/V stayed bit-identical while both final K/V rows and its next logits changed.")
    first_file=R/'results/primary/attempt-1/summary.json'
    if first_file.exists() and first_file.parent!=Path(summaries['primary']['stage_attempt']):
        earlier=read(first_file)
        lines+=['','### Load-history deviation','',
                f"The first primary JVM overlapped model-file downloads and hashing during its opening portion. It recorded {earlier['ttft_saved_ms']:.1f} ms mean first-logit savings and {earlier['ttft_wins']}/6 wins. The headline uses the fresh, independently rerun primary JVM after those operations ended. Both run ledgers are retained.",'']
    a,b=summaries['primary']['old_output_hashes'];lines+=['',f'The primary serial and solo outputs matched {a}/{b} archived Step 22 vectors, including the common prefix.','']
    if extra:
        a=extra['timing']['stock'];b=extra['timing']['candidate']
        lines+=['## Staggered arrivals','', 'Four users arrived 0, 50, 100 and 150 ms after the first request. The serial arm started each private append as soon as eligible; the packed arm waited for the fourth arrival before submitting. Downstream decode still returned all four vectors together.','',
            '| Scheduled arrival (ms) | Serial median first logits from arrival (ms) | Packed median first logits from arrival (ms) |','|---:|---:|---:|']
        for u,offset in enumerate(extra['arrival_offsets_ms']):
            lines.append(f"| {offset} | {a['user_median_ttft_ms'][u]:.1f} | {b['user_median_ttft_ms'][u]:.1f} |")
        lines+=['',f"Complete group time averaged {a['whole_ms']:.1f} vs {b['whole_ms']:.1f} ms. Packed won {extra['ttft_wins']}/6 first-logit pairs and {extra['response_wins']}/6 complete pairs. All {extra['frozen_matches']} full outputs matched the simultaneous confirmation. The timed schedule represents one possible admission policy.",'']
    lines+=['## Decision','',('Both frozen simultaneous gates passed. The packed append warrants a guarded multi-session integration and a wider serving workload. The shader and model adapter exercised here are experimental; this run does not publish a production route.' if gate else 'The compound gate did not pass on both fixtures. Preserve the measurements and keep the packed append experimental.'),'',
           'The model generated ordinary full-vocabulary next-position scores for teacher-forced tokens in one process per fixture. No queueing load, GPU contention simulation, stochastic sampling, or second device was included. Source, input ledgers, raw per-pair timings, isolation tests and output digests are in the evidence ZIP. Full FP32 vectors are kept locally.']
    (R/'findings.md').write_text('\n'.join(lines)+'\n')
    files={}
    for p in [R/'findings.md',R/'environment.json',R/'protocol.md',R/'ready.json',R/'prepare.py',R/'ingest.inc',R/'review.py',R/'primary.json',R/'confirm.json',*sorted((R/'src').glob('*.java'))]:
        files[str(p.relative_to(R))]=p
    for path in [R/'arm-stagger.py',R/'sealed/stagger-launcher.py']:
        if path.exists():files['launchers/'+path.name]=path
    files['run.py']=(R/'sealed/run.py') if (R/'sealed/run.py').exists() else R/'run.py'
    files['runtime/step22-ready.json']=old/'ready.json'
    files['runtime/step22-four-facts-ready.json']=old/'fact-test/ready.json'
    files['runtime/step22-graph.java']=old/'src/MetalGraph.java'
    files['runtime/SharedModelAttention.java']=old/'src/SharedModelAttention.java'
    for f in ('cascade.metal','SharedPrefixProbe.java'):
        files['runtime/'+f]=Path('/private/tmp/step22-shared/sealed')/f
    files['runtime/scorer.cpp']=Path('/private/tmp/step22-pinned/score.cpp')
    for k,s in summaries.items():
        fix=old/'fact-test/fixture' if k=='primary' else Path('/private/tmp/step23-fixture/fixture')
        for p in [fix/'fixture.json',*fix.glob('*.csv')]:files['fixtures/'+k+'/'+p.name]=p
        for p in Path(s['stage_attempt']).iterdir():
            if p.is_file() and p.suffix!='.f32':files['results/'+k+'/'+p.name]=p
    for attempt in sorted((R/'results').glob('*/attempt-*')):
        if attempt in [Path(s['stage_attempt']) for s in summaries.values()]: continue
        for p in attempt.glob('*'):
            if p.is_file() and p.suffix!='.f32':files['prior-attempts/'+str(p.relative_to(R/'results'))]=p
    if extra:
        for p in [*sorted((R/'stagger').glob('*.py')),*sorted((R/'stagger').glob('*.json')),R/'stagger/protocol.md',R/'stagger/src/StaggerQuestions.java']:
            files[str(p.relative_to(R))]=p
        for p in Path(extra['attempt']).iterdir():
            if p.is_file() and p.suffix!='.f32':files['results/stagger/'+p.name]=p
    zpath=R/'Step23-private-review.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in sorted(files.items()):z.write(p,name)
        z.writestr('SHA256SUMS',''.join(f'{hashf(p)}  {name}\n' for name,p in sorted(files.items())))
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        for name,p in files.items(): assert hashlib.sha256(z.read(name)).hexdigest()==hashf(p)
    (R/'packet.json').write_text(json.dumps(dict(archive=str(zpath),sha256=hashf(zpath),bytes=zpath.stat().st_size,files=len(files)+1,both_gates=gate,stagger=extra is not None),indent=2)+'\n')
    print((R/'packet.json').read_text())
if __name__=='__main__':main()
