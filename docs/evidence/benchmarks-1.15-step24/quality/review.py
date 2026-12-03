"""Render a human-readable checkpoint quality report and verify the standalone review ZIP."""
import csv,hashlib,io,json,zipfile
from common import ROOT,OLD,ARMS,PROSE,read,lines,write,sha
from pathlib import Path
from collections import Counter,defaultdict
def rows(n):
    with (ROOT/n).open(newline='') as f:return list(csv.DictReader(f))
def main():
    a=read(ROOT/'analysed.json');sc=rows('scores.csv');rob=rows('source-robustness.csv');ds=rows('paired-changes.csv')
    metrics=['best4','unrestricted1','generated']
    cs={r['id']:r for r in lines(ROOT/'loom-cue-order.jsonl')+lines(PROSE)}
    js=lines(ROOT/'joined.jsonl');jd={(x['model'],x['id']):x for x in js}
    text=['# Step 24 · What the released checkpoints actually answered','','Loom retains a measurable advantage, and the new prose sets its present limit. It gave correct eight-token answers on both fact-swapped variants of 8/32 independent two-passage prose pairs, versus 0/32 for ordinary Pythia and 1/32 for mHC. Across the supplied locker and museum families, Loom completed all four renderings of 14/56 source pairs. Both comparator checkpoints completed 0/56 in all four. Keep the Loom reference prototype. These short tasks establish a checkpoint-specific retrieval advantage; most new prose pairs remained incomplete.','',
          'All three model checkpoints scored the same prompts with BF16 parameters on the 40-core M4 Max. Greedy decoding allowed eight new tokens or an earlier EOS. “Best of four” ranks the supplied answers. “First token” requires the gold answer token to be the unrestricted vocabulary argmax. “Generated” requires the continuation to assert a single correct answer under the frozen model-blind rubric. Both fact-swapped items must succeed to complete a pair.','',
          '| Model | Source | Fact order | Answer cue | Best of four | First token | Generated |',
          '|---|---|---|---|---:|---:|---:|']
    for r in sc:
        n=r['pairs'];text.append('| '+' | '.join([r['model'],r['family'],r['order'].replace('_',' '),r['cue'],*[r[m+'_pairs']+'/'+n for m in metrics]])+' |')
    text+=['','## Robustness across prompt renderings','',
           '| Model | Source | Source pairs | Best of four, all versions | First token, all versions | Generated, all versions | Generated, any version |',
           '|---|---|---:|---:|---:|---:|---:|']
    for family in sorted({r['family'] for r in rob}):
        for model in ARMS:
            v={r['metric']:r for r in rob if r['model']==model and r['family']==family}
            text.append('| '+' | '.join([model,family,v['generated']['source_pairs'],*[v[m]['all_renderings'] for m in metrics],v['generated']['any_renderings']])+' |')
    text+=['','In the 448 supplied texts, four versions of each of 112 source items give 56 independent source pairs across two families. Within-family comparisons retain original pair identity. The full table reports exactly which changes in cue, presentation order, or checkpoint fixed previously failed pairs or spoiled previously complete ones. [Paired comparisons](paired-changes.csv) · [Source pair robustness](source-robustness.csv)','',
           '## The “incorrect” continuations','']
    text[-2:]=['## Which changes helped Loom greedy answers','',
               '| Comparison | Source and unchanged condition | Complete pairs corrected | Complete pairs spoiled |',
               '|---|---|---:|---:|']
    for r in ds:
        if r['metric']!='generated' or r['kind'] not in ('cue','order') or not r['first'].startswith('loom / '):continue
        _,fam,order,cue=r['first'].split(' / ')
        change='Cloze → question' if r['kind']=='cue' else 'Bindings first → values first'
        fixed=order if r['kind']=='cue' else cue
        text.append(f"| {change} | {fam}, {fixed.replace('_',' ')} | {r['corrected']} | {r['spoiled']} |")
    text+=['','## Reading past the first token','',
           'Loom’s unrestricted first token after the question cue completed 0/32 locker pairs in both fact orders under the exact lowercase token-ID criterion. Matching the first surface word case-insensitively recovered 16/32 binding-first and 21/32 values-first, the same as reading the full eight-token answer there. On museum questions the model often began with “The”. Case folding recovered zero complete pairs in either order, while reading the continuation recovered 15/24 and 22/24. These metrics distinguish formatting from the ability to supply the right answer. [Case normalization sensitivity](first-word-sensitivity.csv) · [Verbatim Step 23 controls](original-controls.csv)','',
           'The original museum controls mix first and second presentation orders. On those exact prompts Loom reproduced 21/24 unrestricted pairs, and eight-token answers also completed 21/24. On the original locker control the scores were 12/32 and 13/32, respectively.','',
           '## The “incorrect” continuations','']
    dr=Path(read(ROOT/'results/loom/latest.json')['attempt']);rr=lines(dr/'predictions.jsonl')
    bad=[r for r in rr if r['family']=='locker' and r['step23_control'] and r['top_vocab_text'].strip().lower()=='incorrect']
    assert len(bad)==27
    outcome=Counter('gold assertion' if jd['loom',r['id']]['generated'] else 'other assertion' if jd['loom',r['id']]['assertion'] else 'no asserted candidate' for r in bad)
    text += [f"On the 27 original locker questions where Loom’s first word was “incorrect”, eight-token continuations contained {outcome['gold assertion']} gold assertions, {outcome['other assertion']} other assertions and {outcome['no asserted candidate']} with no single asserted candidate under the rubric. This separates an eventual correct answer from a lead-in that never names one.",'']
    text+=['## Implementation checks','',
           '| Checkpoint | Step 23 forced + unrestricted controls | Largest four-candidate logit difference | Cache top match on short anchors | Largest cache/full-prefix logit difference |',
           '|---|---:|---:|---:|---:|']
    for model in ARMS:
        s=a['inputs'][model]
        text.append(f"| {model} | {s['controls']}/{s['controls']} | {s['max_control_delta']:.5f} | {s['cache_top_matches']}/{s['cache_checks']} | {s['cache_max_abs']:.5f} |")
    text+=['',f"Model identity and gold were hidden for manual decisions on {a['blind_total']} distinct unresolved or candidate-free fragments. Identical fragments with the same entity context shared one decision. Two independently sealed readings agreed on all 103 distinct reviewed fragments covering 530 responses. Any mentioned intermediate was matched against the first-hop assignment with the final gold hidden. [Independent blind agreement](blind-agreement.json) Candidate scores, generated token IDs, raw decoded text and the blind decision ledger are archived. Generated-answer findings depend on the eight-token cap and the frozen rubric. The architecture comparison spans independently trained checkpoints. A single templated task does not establish general multi-passage reasoning.",'',
           'All reported model outputs come from the pinned checkpoint runs. The Java numerical and performance experiment is a separate investigation. [Frozen scoring protocol](protocol.md) · [Item decisions](joined.jsonl) · [Model-blind adjudication](blind-decisions.json) · [Individual quality metrics](scores.csv)']
    (ROOT/'findings.md').write_text('\n'.join(text)+'\n')
    out=ROOT/'Step24-quality-review.zip'
    names=['qualifiers.py','record-blind.py','independent-blind.json','blind-agreement.json','original-controls.csv','first-word-sensitivity.csv','reproduce.md','README.md','loom-cue-order.jsonl','freeze.json','analysis-freeze.json','analysis-freeze-v2.json','analysis-freeze-v3.json','sentences.py','frozen-v1/sentences-before-synonyms.py','semantic-review-freeze.json','semantic-qualification.md','frozen-v1/blind.py','frozen-v1/analysis.py','judge.py','referents.py','context-qualification.json','frozen-v1/blind-before-entity.py','adjudication.tsv','independent.py','independent-check.json','protocol.md','answers.py','blind.py','evaluate.py','run.py','review.py','common.py','analysis.py','blind-fragments.jsonl','blind-receipt.json','blind-decisions.json','analysed.json','scores.csv','joined.jsonl','source-robustness.csv','paired-changes.csv','findings.md']
    files=[(ROOT/p,p) for p in names]
    for p in (ROOT/'results').rglob('*'):
        if p.is_file() and p.name not in ('__pycache__',) and p.stat().st_size<20_000_000:files.append((p,p.relative_to(ROOT).as_posix()))
    files.append((PROSE,'prose/probe.jsonl'))
    for x in ('build.py','freeze.json'):
        if (PROSE.parent/x).exists():files.append((PROSE.parent/x,'prose/'+x))
    # Preserve author-source and dependency pins. HF weight tensors are separately preserved machine-locally.
    for m in ARMS:files.append((OLD/'meta'/(m+'-verified.json'),'assets/'+m+'-verified.json'))
    files.extend((OLD/x,'step23-source/'+x) for x in ('loom_attention.py','study.py','download.py'))
    dig={n:sha(p) for p,n in files};assert len(dig)==len(files)
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for p,n in files:z.write(p,n)
        z.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in sorted(dig.items())))
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist())==len(dig)+1 and z.testzip() is None
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in dig.items())
    write(ROOT/'packet.json',dict(archive=str(out),sha256=sha(out),bytes=out.stat().st_size,members=len(dig)+1))
if __name__=='__main__':main()
