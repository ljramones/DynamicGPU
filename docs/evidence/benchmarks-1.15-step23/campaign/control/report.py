"""Combine verified private-prefill, released-checkpoint, and CPU schedule measurements."""
from pathlib import Path
import csv
import json
from pair_audit import audit,read
from deliver import GROUPS,ROOT,DOC
def load(p):return json.loads(p.read_text())
def write_csv(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    private,arch,molt=(GROUPS[k] for k in ('private','architectures','molt'))
    data={k:load(private/(k+'.json')) for k in ('primary','confirm')}
    assert all(s['observations']==6 for s in data.values())
    notes=['# Step 23 · Batched private questions and the first architecture experiments','']
    if (ROOT/'headline.md').exists():
        notes+=[(ROOT/'headline.md').read_text().strip(),'']
    notes+=[
           '## Private questions on an occupied 32K cache','',
           'Four request branches share one resident Llama 3.1 8B Instruct Q4_K_M on the 40-core M4 Max. Stock encodes the private questions in four sequential appends. The candidate packs their activation rows into one checked submission, tracks positions separately, and attends to each branch through its own causal page table. Both arms then run exactly the same shared-prefix decoder and return full FP32 vocabulary scores for 24 teacher-forced positions per branch. The first four output arrays become available together. Times below are measured from request admission.','',
           '| Independent JVM and questions | Private rows | First logits, serial → packed (median) | Complete group, serial → packed (mean) | Faster first / complete pairs |',
           '|---|---:|---:|---:|---:|']
    for k,name in [('primary','Book and four records'),('confirm','Field register, unequal questions')]:
        s=data[k];t=s['timing'];a=t['stock'];b=t['candidate']
        notes.append(f"| {name} | {sum(s['counts'])} | {a['median_hot_ttft_ms']:.0f} → {b['median_hot_ttft_ms']:.0f} ms | {a['mean_response_ms']:.0f} → {b['mean_response_ms']:.0f} ms | {s['ttft_wins']}/6 · {s['response_wins']}/6 |")
    notes+=['','Question ingestion used four checked submissions in the serial arm and one in the packed arm. The second fixture had question lengths of 18, 32, 47, and 72 tokens, including the final token consumed by decode. The timing and accuracy gates were frozen before running either fixture. The first book-prompt run overlapped checkpoint transfer and hashing. A fresh, quiet repeat supplies its headline. The original attempt is retained.','',
            '| Fixture | Serial vs packed full-logit gate | Bit-identical positions | Top token matches | Packed retrieves gold at rank 1 | Isolation checks |',
            '|---|---:|---:|---:|---:|---:|']
    for k,name in [('primary','Book'),('confirm','Field register')]:
        s=data[k];q=s['quality']['stock-vs-candidate'];gold=[r for r in s['retrieval'] if r['mode']=='candidate']
        notes.append(f"| {name} | {q['passed']}/{q['checked']} | {q['bit_identical']}/{q['checked']} | {q['top1_equal']}/{q['checked']} | {sum(x['rank']==1 for x in gold)}/{len(gold)} | {s['isolation']['passed']}/{s['isolation']['checks']} |")
    stg=private/'stagger/summary.json'
    if stg.exists():
        s=load(stg);a=s['timing']['stock'];b=s['timing']['candidate']
        notes+=['',f"For the fixed 0/50/100/150 ms arrival pattern, the first user's median first-logit time was {a['user_median_ttft_ms'][0]:.0f} ms serial and {b['user_median_ttft_ms'][0]:.0f} ms packed. Whole-group time averaged {a['whole_ms']:.0f} and {b['whole_ms']:.0f} ms. The serial arm could start work at the first arrival. The packed arm waited for the fourth. All four results were delivered together in both arms. A streaming service that independently releases replies needs its own queueing measurement."]
    notes+=['','Advance packed ingestion to a guarded NNJava multi-session route. On the two simultaneous fixtures, mean time to first logits fell by 556 and 438 ms. GPU execution accounted for about 99% of the ingestion saving in each. Both routes retrieved seven of the eight requested codewords at rank one. The remaining codeword ranked 20th even with a single user. A product implementation should preserve each caller’s precision policy, including when the total across independently short questions reaches the 512-row reconstruction threshold. Measure per-user delivery under ordinary queue traffic before setting a batching deadline. [Private-question report and source](private/findings.md)','',
            '## Current released-checkpoint evidence','',
            'All models scored the same 128 frozen prompts on PyTorch MPS. A pair counts only when both counterfactual variants are correct. Each item requires choosing one of four single-token answers. Ordinary Pythia, LoomPythia and mHC-Pythia were separately trained. The LoopFormer rows reuse one state dictionary and vary only the number of uniform passes. The experiment measures output quality. Latency comparisons require a separate advancing-decode benchmark.','']
    all_scores={};all_contrasts={}
    for scope,label in [('screen','Frozen locker and parcel probe'),('held','Independent pavilion and visitor probe'),('graded','LoopFormer difficulty calibration')]:
        files={}
        for m in ('pythia','loom','mhc','loop'):
            latest=arch/'results'/scope/m/'latest.json'
            if latest.exists():
                d=Path(load(latest)['attempt'])
                keys=['loop2','loop4','loop8'] if m=='loop' else [m]
                for key in keys:files[key]=d/(key+'.jsonl')
        if not files:continue
        fixture={'screen':arch/'packet/probe.jsonl','held':ROOT/'held-out/probe.jsonl','graded':ROOT/'graded/probe.jsonl'}[scope]
        score,contr=audit(read(fixture),files);all_scores[scope]=score;all_contrasts[scope]=contr
        od=ROOT/'audit'/scope;od.mkdir(parents=True,exist_ok=True)
        write_csv(od/'scores.csv',score);write_csv(od/'contrasts.csv',contr)
        table_header='| Checkpoint | Direct items | Direct complete pairs | Two-hop items | Two-hop complete pairs |'
        if scope=='graded':
            table_header='| Uniform passes | Repetition items | Repetition complete pairs | One-hop items | One-hop complete pairs |'
            notes+=['After the original LoopFormer result, we froze an easier 64-item fixture to distinguish copying the most recent color from binding a color to one of two named objects. The one-hop task needs one literal lookup. The trial uses the same trained checkpoint and four candidate colors.','']
        notes+=[f'### {label}','',table_header,
                '|---|---:|---:|---:|---:|']
        for key in files:
            d,t=[next(v for v in score if v['model']==key and v['task']==k) for k in ('direct','two_hop')]
            notes.append(f"| {key} | {d['items_correct']}/{d['items']} | {d['pairs_passed']}/{d['pairs']} | {t['items_correct']}/{t['items']} | {t['pairs_passed']}/{t['pairs']} |")
        notes+=['',f'[Raw-logit rescoring](audit/{scope}/scores.csv) · [Corrected and spoiled items and pairs](audit/{scope}/contrasts.csv)','']
    notes+=['The original packet’s independent oracle recovered every label. A constant color scored 32/128 items and no complete pair. The additional signed two-gold contrast in the audit measures whether swapping facts moved their relative logits in the correct direction. It cannot recover credit for an incorrect answer. A different architecture score may reflect differences in training. [Pinned snapshots, environment, scored predictions and model comparisons](architectures/findings.md)','']
    if (ROOT/'architecture-decision.md').exists():notes+=[(ROOT/'architecture-decision.md').read_text().strip(),'']
    notes+=['## MoLT schedule semantics and trained control','',
            'The minimal U-MoLT code is public. The authors’ Table 6 trained state dictionary was unavailable from the checked upstream sources. The test below uses an explicitly separate, locally trained byte model. It tests the feedback schedule and a small training workload. The published large-model accuracy and H20 latency remain paper results.','']
    m=load(molt/'summary.json');rs=m['results']
    notes+=['| Same frozen local U-MoLT weights | Mean held-out byte loss | Byte perplexity | Correct next bytes | Mean full-window CPU seconds |',
            '|---|---:|---:|---:|---:|']
    for k in ['fixed2','hybrid2','fixed1']:
        x=rs[k];notes.append(f"| {k} | {x['ce']:.4f} | {x['ppl']:.4f} | {x['correct']}/{m['targets']} | {x['mean_wall_s']:.3f} |")
    notes+=['',f"The hybrid schedule saved {100*m['fixed2_hybrid2_fraction_saved']:.1f}% of mean timed CPU work in a complete window and won {m['fixed2_hybrid2_pairs_faster']}/16 paired wall-time comparisons. Its top prediction changed on {m['changed_top']} bytes, correcting {m['recovered']} errors and spoiling {m['spoiled']} correct predictions. The causal tests included perturbations at the current and future position, same-boundary reference unrolls deep enough to stabilize the suffix, and comparisons against fixed-1 and fixed-2 executions. The locally trained control used 47,504 parameters, 320 updates, and eight disjoint held-out windows. Its PPL is per byte. [Implementation, causal checks, source availability and training evidence](molt/findings.md)",'']
    if (ROOT/'molt-extra.md').exists():notes+=[(ROOT/'molt-extra.md').read_text().strip(),'']
    plain=load(molt/'plain-summary.json')
    notes+=[f"The separately trained conventional causal decoder had {plain['parameters']:,} unique parameters, received the same 163,840 training targets and evaluated the same {plain['targets']:,} held-out bytes. Its byte perplexity was {plain['ppl']:.4f}, with {plain['correct']:,} correct next bytes and {plain['mean_wall_s']:.3f} s/window in its own CPU process. The comparison matches data, updates and nearly matches parameter count. Training compute differs. The ordinary decoder was faster than hybrid on this implementation. The U-MoLT schedules scored lower perplexity than the ordinary control.",'']
    notes+=['## Scope of the decision','',
            'The M4 benchmark changes only a research adapter. The production integration and its API qualification remain future work. The architecture timings in this study apply only to the specified local control. The raw captures and weights remain on the machine. The small review ZIP contains the inputs, executable harness sources, compact timing and quality evidence, and checksums. [Run plan](campaign/plan.md) · [Shared lock receipt](campaign/lock.json)']
    (ROOT/DOC).write_text('\n'.join(notes)+'\n')
if __name__=='__main__':main()
