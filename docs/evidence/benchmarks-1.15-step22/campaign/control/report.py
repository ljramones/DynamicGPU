"""Generate the Step 22 engineering decision from checked raw component ledgers."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT=Path('/private/tmp/step22')
P=Path('/private/tmp/step22-pinned')
C=Path('/private/tmp/step22-capture')
F=Path('/private/tmp/step22-four')
S=Path('/private/tmp/step22-shared')
def load(p):return json.loads(p.read_text())
def rows(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def main():
    scopes={'short4':('Original 4K',128),'legacy32':('Original 32K',512),'independent32':('Independent 32K',512)}
    results={k:load(P/'results'/k/'summary.json') for k in scopes}
    o=load(P/'origins.json')
    report=['# Step 22 · Pinned decode comparison and long-context inference research','',
            '## Single-request decode on the M4 Max','',
            'Historical NNJava ran the Step 10 class files with their original Metal resources. Current NNJava ran the selected Step 21 package. All three resident engines read the same Llama 3.1 8B Instruct Q4_K_M checkpoint and identical teacher-forced token IDs. Each synchronous call returned 128,256 FP32 logits. Observations are six balanced, paired complete responses per workload, from one set of resident processes per prompt. Timing excludes model load, prefix preparation, and disk output. Each timed response followed a full warm response on the same engine.','',
            '| Occupied prompt | Calls | Step 10 tok/s | Step 21 tok/s | llama.cpp tok/s | NNJava gain | Current/native | Whole response saved | Step 21 wins |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,(name,n) in scopes.items():
        summary=results[k]['timing']['response'];a=summary['arms']
        s,b,ref=[a[x] for x in ('step10','step21','native')];delta=summary['contrasts']['step10-minus-step21']
        report.append(f"| {name} | {n} | {s['tok_s']:.2f} | {b['tok_s']:.2f} | {ref['tok_s']:.2f} | {100*(b['tok_s']/s['tok_s']-1):+.1f}% | {100*b['native_share']:.1f}% | {delta['ms_saved_per_token']*n:.0f} ms | {delta['faster_after']}/6 |")
    a=results['short4']['timing']['response']['arms']
    gap0=a['step10']['ms_token']-a['native']['ms_token'];gap1=a['step21']['ms_token']-a['native']['ms_token']
    report+=['',f"On the 4K workload the measured gap to native fell from {gap0:.3f} to {gap1:.3f} ms/token. That closes {100*(1-gap1/gap0):.1f}% of the original gap in this run. The previously quoted 31% throughput increase compared separate historical sessions. These paired results provide the cumulative figure for this machine and checkpoint. The 32K rows include fresh 512-token native responses.",'',
             '| Occupied prompt | Step 10 vs native pass | Step 21 vs native pass | Step 21 top token equal | Step 21 worst KL (nats) | Frozen hashes equal |',
             '|---|---:|---:|---:|---:|---:|']
    for k,(name,n) in scopes.items():
        z=results[k]['scores'];h=z['checks']['step10'];b=z['checks']['step21']
        report.append(f"| {name} | {h['pass_count']}/{h['compared']} | {b['pass_count']}/{b['compared']} | {b['top1_equal']}/{b['compared']} | {b['max_kl']:.6f} | {z['frozen_checked']-z['frozen_failed']}/{z['frozen_checked']} |")
    matched=positions=0
    for s in results.values():
        ledger=rows(Path(s['attempt'])/'hashes.csv')
        lookup={(v['arm'],v['position']):v['sha256'] for v in ledger}
        pts={v['position'] for v in ledger}
        positions+=len(pts)
        matched+=sum(lookup['step10',p]==lookup['step21',p] for p in pts)
    report+=['',f"Step 10 and Step 21 returned bit-identical complete vocabulary vectors at {matched:,}/{positions:,} positions. On the independent 32K sequence, one near-tie yielded a different top token in native, within the frozen gate.",
             '',f"GPU revisions were Step 10 `{o['step10_gpu_revision'][:12]}` and Step 21 `{o['step21_gpu_revision'][:12]}`. llama.cpp used `{o['llama_cpp_revision'][:12]}`. Numerical acceptance checks finiteness, RMS ≤0.15, max absolute difference ≤1, KL ≤0.01 nat, and each top token's rank in the other vector ≤5. [Schedules, traces and per-window comparisons](pinned/findings.md)",'',
             '## Four conversations sharing a 32K document','',
             'Both attention routes read the same paged FP16 keys and values. Four forked requests share 512 physical pages and receive private suffix pages. The candidate transposes the queries, runs matrix attention on the shared prefix, and combines its FP32 output and log-sum-exp with the private suffix for each request. All three operations are timed. No second KV representation is materialized. The runtime selects stock for a single request or unrelated prefixes.','',
             'In the two-layer synthetic primitive probe the shared route won all 24 paired rounds. Median synchronous attention wall time fell 32.1% on linear pages and 34.0% on shuffled pages. Of 65,536 candidate half-precision values on the shared fixtures, 16,686 differed from stock. Both routes passed the independent FP64 reference checks over all 294,912 scalars, including controls. [Primitive protocol, schedules and checks](shared-prefix/findings.md)','']
    f=load(F/'summary.json');t=f['timing'];q=f['quality']
    report+=['The full-checkpoint follow-up used an experimental four-request adapter. Both arms used the same resident model, 32 physical layers and four real vocabulary projections per batch. Four co-arriving requests each consumed 24 advancing token IDs after forking the same independent prompt. Each fork retained the original 512 physical pages and wrote to its own private suffix. This is an experimental measured serving pattern; the production checkpoint adapter still exposes one live session.','',
             '| Real four-request model | Output tok/s, aggregate | Complete response, all 96 outputs | Median hot first logits | p95 subsequent synchronous call per user |',
             '|---|---:|---:|---:|---:|']
    for name,k in [('Batched stock','stock'),('Shared prefix','candidate')]:
        x=t[k];report.append(f"| {name} | {x['output_tokens_s']:.2f} | {x['mean_response_ms']:.1f} ms | {x['median_hot_ttft_ms']:.1f} ms | {x['p95_user_interval_ms']:.1f} ms |")
    report+=['',f"Whole-response saving averaged {mean(f['response_savings_ms']):.1f} ms per group of four responses, with {f['faster_pairs']}/6 faster pairs. The single cold 32K prefill on the resident model took {f['cold_prefix_s']:.2f} s. Hot first-logit latency includes creating four forks and returning four complete vocabulary vectors after their first supplied tokens. Each batch delivers four outputs at the same instant. Cold model loading, sampling, queuing between independent arrivals and tokenization are outside this experiment.",'',
             '| Full-output comparison | Passed | Top token equal | Bit identical | Max KL (nats) | Maximum logit difference |',
             '|---|---:|---:|---:|---:|---:|']
    for name,k in [('Batched stock vs individual sessions','solo-vs-stock'),('Shared prefix vs batched stock','stock-vs-candidate'),('Shared prefix vs individual sessions','solo-vs-candidate')]:
        x=q[k];report.append(f"| {name} | {x['passed']}/{x['total']} | {x['top1_equal']}/{x['total']} | {x['bit_identical']}/{x['total']} | {x['max_kl']:.6f} | {x['max_abs']:.4f} |")
    qual=all(x['passed']==x['total'] for x in q.values())
    report+=['',('All three comparisons met the predeclared model-level numerical checks on this fixture. Additional independent prefixes and close-token prompts would be needed to qualify an optional multi-session route.' if qual else 'At least one full-model comparison missed the numerical gate. Keep this four-session graph experimental. Separate the stock batch-versus-individual effect from the change attributable to shared attention before pursuing integration.'), 'The original single-session vectors were checked on all four teacher-forced branches, with 25 positions also tied to the archived Step 21 public route. [Model protocol](four-requests/protocol.md) · [Paired model timings](four-requests/arrivals.csv) · [Logit metrics](four-requests/summary.json)','',
             '## Can conservative summaries avoid long-context KV reads?','',
             'The observer recorded real post-RoPE queries and FP16 keys and values at all 32 layers. Each of three 32K prompts supplied two real decode positions, giving 6,144 query-head observations. The third prompt placed a unique codeword at token 128. Capture downloads were outside timed decode. The CPU used per-page coordinate extrema to upper-bound the softmax mass that could be omitted. The traffic estimate charges the actual union across the four query heads sharing each KV head, as well as the summary and page table. Fixed-budget and dense-information controls distinguish a weak bound from the information available to an oracle.','',
             '| 32K prompt | Conservative useful bytes / dense | Heuristic 25% useful bytes / dense | Max relative L2, CPU dense vs Metal |',
             '|---|---:|---:|---:|']
    kv=load(C/'packet.json')
    for k,name in [('legacy32','Original'),('independent32','Independent'),('retrieval32','Early fact')]:
        x=load(C/'analysis'/k/'summary.json');report.append(f"| {name} | {x['bounded']['useful_read_fraction']:.4f}× | {x['fixed25']['useful_read_fraction']:.4f}× | {100*x['dense_vs_metal']['max_relative']:.4f}% |")
    ans=load(C/'analysis/retrieval32/summary.json')['retrieval_control']
    report+=['',f"Stock ranked the expected codeword at {ans['stock_rank']}. "+('The tested conservative design met its predeclared byte and error gates. The next qualification is an explicit opt-in Metal trial.' if kv['gate'] else 'The tested conservative design missed its predeclared gate. Retain dense exact attention. A smaller fixed page budget can reduce estimated reads but has a different error contract.'),'',
             'The byte ratios reflect the CPU replay of this specific metadata design. They exclude GPU caching, physical transactions and metadata construction. The replay did not run an approximate model through the later layers; model-logit fidelity and GPU speed cannot be inferred from the page budget. [Per-head accuracy, byte accounting and retrieval audit](selective-kv/findings.md)','',
             '## Execution and review','',
             'All GPU stages used the same advisory lock on the 40-core M4 Max. The research harnesses use isolated classes and packages. The shipping runtime remains Step 21. The compact packet holds the receipts, schedules, metrics, shader, tested code and raw-data hashes. The local raw directory also contains the captured FP16 caches and FP32 output vectors. [Campaign protocol](campaign/plan.md) · [Lock receipt](campaign/lock.json)']
    facts=load(F/'fact-test/summary.json')
    fact_summary=['## Independent four-question confirmation','',
                  'A fresh process tested four separately tokenized questions on one shared 32K document. Each question asks for a different planted record. The first output includes the per-request work required to ingest the private question. All four paths use actual model logits.','',
                  '| Four-question workload | Aggregate output tok/s incl. questions | Aggregate tok/s after first output | Median private ingestion (ms) | Median hot first logits (ms) | p95 subsequent completion interval (ms) |',
                  '|---|---:|---:|---:|---:|---:|']
    for k,name in [('stock','Batched stock'),('candidate','Shared prefix')]:
        x=facts['timing'][k]
        fact_summary.append(f"| {name} | {x['output_tokens_s']:.2f} | {x['post_first_output_tokens_s']:.2f} | {x['median_private_ingest_ms']:.1f} | {x['median_hot_ttft_ms']:.1f} | {x['p95_user_interval_ms']:.1f} |")
    x=facts['quality']['stock-vs-candidate']
    fact_summary+=['',f"The shared route won {facts['faster_pairs']}/6 paired complete responses. Shared vs batched stock passed {x['passed']}/{x['total']} full-vocabulary checks, choosing the same top token at {x['top1_equal']}/{x['total']} positions. [Question texts, solo comparisons, gold ranks and per-pair results](four-requests/fact-test/findings.md)",'']
    i=report.index('## Can conservative summaries avoid long-context KV reads?')
    report[i:i]=fact_summary
    report+=['','The shared-prefix experiment builds on the attention decomposition in Hydragen. The selective-read experiment tests a coordinate-extrema page summary and an omitted-mass bound against hardware captures. It is a narrower feasibility screen than RefineKV’s clustering and refinement algorithm. [Hydragen](https://arxiv.org/abs/2402.05099) · [RefineKV](https://arxiv.org/abs/2611.28171)']
    failed=[load(p) for p in (ROOT/'stages').glob('*.json') if load(p).get('exit')!=0]
    if failed:report+=['','### Recorded failed attempts','']+[f"- `{r['ticket']}` exited {r['exit']}. See the retained execution receipt and log." for r in failed]
    (ROOT/'benchmarks-1.15-step22.md').write_text('\n'.join(report)+'\n')
if __name__=='__main__':main()
