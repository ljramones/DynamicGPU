"""Build the public-facing tables from checksummed hardware logs."""
import csv
import json
from package import DOC,R,GROUPS

def read_csv(p):
    with p.open() as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text())
def main():
    t=['# Step 24 · Independently delivered requests and LoomPythia on the M4 Max','',
       (R/'decision.md').read_text().strip(),'',
       '## NNJava private requests','',
       'Four sessions fork a resident 32,768-token prefix of Llama 3.1 8B Instruct Q4_K_M on the 40-core M4 Max. Each produces 24 full-vocabulary outputs. Independent client threads timestamp actual receipt. Every arm sees the same question IDs, teacher-forced continuation, sampling work and readback. The paired comparison rotates execution order and repeats in a fresh process. The field-register questions range from 18 to 72 tokens. Each policy was timed in eight paired blocks.','',
       '| Arrivals | Policy | User first token p50 / p95 (ms) | First user, mean ms saved¹ | Whole group, mean ms saved¹ | Group wins¹ | Later token interval p95 (ms) |',
       '|---|---|---:|---:|---:|---:|---:|']
    names={'independent':'Independent','group':'Serial, group release','packed0':'Pack ready requests','packed50':'Pack, wait up to 50 ms','packed150':'Pack, wait up to 150 ms'}
    for q in read_csv(R/'audit/serving-summary.csv'):
        fmt=lambda k:f"{float(q[k]):.0f}"
        ref=q['arm']=='independent'
        t.append('| '+' | '.join([q['trace'],names[q['arm']],fmt('user_first_p50_ms')+' / '+fmt('user_first_p95_ms'),
            '—' if ref else fmt('first_arriver_mean_saved_ms'),'—' if ref else fmt('group_mean_saved_ms'),'—' if ref else q['group_wins']+'/'+q['pairs'],fmt('interval_p95_ms')])+' |')
    t+=['','¹ Each saving uses the immediate, independently delivered request in the same process, trace and block as its control. A negative saving means the customer waited longer. Client first-token percentiles pool the users for that trace. The first-user column keeps the earliest arrival distinct. For simultaneous arrivals this is the first user serviced under the frozen ordering. Each percentile describes this replay.','','The research control from Step 23 separately times the old shared decoder with group release. The new API keeps one owner thread, independent session state and full output arrays per client. Group latency uses the interval from earliest arrival until the last client receives its 24th token. [Per-client events, GPU timing, lifecycle checks and implementation](serving/findings.md) · [Independent block-by-block timing calculation](audit/serving-trials.csv)','']
    t+=['For four simultaneous users generating 24 positions each, the historical shared-prefix decoder finished in 3.694 s in its own JVM. The new policy that packs every ready question and delivers the continuing tokens individually took 5.413 and 5.269 s in the two timing JVMs. Independent service took 5.809 and 5.705 s. The historical timing includes a different decode algorithm and the group-release contract. A future serving trial can coalesce ready decode calls while preserving each client’s independent delivery time.','',
        'In the opt-in API, the owner thread forks a committed session, calls `Session.question(ids)` for each request, passes the ready handles to `LlamaModel.ingestQuestions(...)`, and calls `finish()` to obtain each caller’s vocabulary scores. Closing a pending handle cancels that branch’s tentative writes. Precision on a fork applies to appended tokens. The shared prefix carries the numerical history of its parent. [NNJava code and revision history](code/revision.json)','',
        '## LoomPythia answers from released checkpoints','',
        'The supplied 448 questions are four renderings of 56 counterfactual pairs. A source pair passes the robustness measure below only when **both** answers are right under **all four** renderings. The new prose cases were frozen before model outputs. They use two passages about workshop assignments and metal deliveries, or guest seating and food. In each pair a swap in one passage changes the gold answer while the words, other passage and question stay fixed. Each new pair has one rendering.','',
        '| Checkpoint | Source family | Source pairs | Both correct across renderings, best of four | Unrestricted first token | Asserted answer within eight tokens |','|---|---|---:|---:|---:|---:|']
    for q in read_csv(R/'audit/quality-source-pairs.csv'):
        t.append('| '+' | '.join(q[k] for k in ('model','family','total','best4','first','assertion'))+' |')
    t+=['','The unrestricted column requires the exact gold token ID, including leading space and case. On the explicit locker questions Loom scored zero complete pairs by that rule. Matching the first surface word case-insensitively recovered 16/32 or 21/32 depending on fact order. Museum answers often began with “The,” so the rest of the continuation was needed. Two independent blind reviews agreed on all 103 ambiguous fragments, representing 530 responses.']
    follow=read_csv(R/'audit/loom-incorrect-followup.csv')
    t+=['',f"On the 27 original locker questions where Loom first said “incorrect,” its next eight tokens asserted the correct color on {sum(r['gold']==r['asserted_cloze'] for r in follow)}/27. With the same facts in the same order and an explicit question, it asserted the correct color on {sum(r['gold']==r['asserted_question'] for r in follow)}/27. These item-level counts describe the original 27 misses. [All 27 side-by-side answers](audit/loom-incorrect-followup.csv)"]
    t+=['','Each checkpoint ran on the same tokenized cases. Three metrics capture different behaviors. The first ranks four candidate logits. The second requires the correct next token across the full vocabulary. The third scores an affirmative short answer under the frozen rubric, with ambiguous fragments reviewed blind to model and gold. Results for each cue and order, all greedy continuations, and the 112 verbatim controls per model are archived. [Model and prompt results](quality/findings.md) · [Independent pair counts for each rendering](audit/quality-cell-scores.csv) · [Independently authored prose fixture](campaign/prose/probe.jsonl)','',
        '## Java reference adapter','',
        'The standalone JDK 25 adapter loads the released 2.8B BF16 checkpoint through NNJava’s existing safetensors reader. Java owns the model graph, layer matrix state, strict-causal attention schedule and session forks. CPU and Apple MPS tensor operations run through ATen using a JNI binding. The regular Maven runtime retains its own inference implementation. The comparisons below use full 50,304-element vocabulary vectors and the same 2,048 token IDs.','']
    p=GROUPS['loomport'];s=load(p/'summary.json')
    t+=['| MPS path | Occupied prompt | First logits (ms) | Advancing decode (ms/token) | tok/s |',
        '|---|---:|---:|---:|---:|']
    for x in s['timings']:
        t.append(f"| {x['arm']} | {x['prompt']} | {x['mean_prefill_ms']:.1f} | {x['mean_decode_ms']:.2f} | {x['tok_s']:.2f} |")
    t+=['','The checkpoint supports 2,048 positions. The final eight advancing calls in the long timing run start at 2,040. The timing is for this reference implementation, including complete output readback. A CPU-only Maven verification overlapped a few seconds of the first timing attempt. The table uses a complete quiet repeat. The port’s exact previous-position matrices have a logical size of 320 KiB per sequence. Full-length K/V payload adds 720 MiB. Workspace and allocator measurements are recorded separately. [Numerical gates, timing controls, peak storage and per-layer diagnostics](loomport/findings.md) · [Independent full-vocabulary recomputation at the six long-prefix anchors](audit/loom-full-logit-check.csv)','',
        '## Reproducibility','',
        'The component packets preserve the failed and retried attempts, frozen inputs, measured outputs, and source hashes. The incremental NNJava Git bundle applies on top of the Step 18 native Metal adapter. All hardware trials used the same advisory lock. [Source bundle](code/NNJava-step24.bundle) · [Code revisions](code/revision.json) · [Lock receipt](campaign/lock.json) · [Machine and base revisions](campaign/environment.json) · [Original commission](campaign/astra-review.md)']
    (R/DOC).write_text('\n'.join(t)+'\n')
if __name__=='__main__':main()
