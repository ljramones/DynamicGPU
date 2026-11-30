"""Write findings and a compact self-verifying archive from the three completed captures."""
import zipfile, subprocess
from config import *
NAMES={'legacy32':'Original','independent32':'Independent','retrieval32':'Early fact'}

def main():
    root=ROOT
    if not (root/'analysis/retrieval32/fact-page.json').exists():
        subprocess.run(['/opt/homebrew/bin/python3.14','-B',root/'needle.py'],check=True,
                       env=dict(os.environ, VECLIB_MAXIMUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
    summaries={k:read(root/'analysis'/k/'summary.json') for k in LAST}
    captures={k:next((root/'results'/k).glob('attempt-*/receipt.json')) for k in LAST}
    reports = ['# Step 22 · Selective page reads on real 32K state',
        '', 'The observation package used the Step 21 Java model and checkpoint, with two extra downloads immediately after the stock decode attention call. These were untimed diagnostics. Each prompt supplied two real decode positions at all 32 layers, 8 KV heads and 32 query heads. The three prompts give 1,536 four-query groups or 6,144 query-head observations. They are correlated observations from one checkpoint.',
        '', '| Prompt | Adaptive bounded, bytes vs dense | Fixed 25% per head, bytes vs dense | Oracle 25% per head, payload + table vs dense | Max relative L2, dense CPU vs Metal |',
        '|---|---:|---:|---:|---:|']
    for k,s in summaries.items():
        reports += [f"| {NAMES[k]} | {s['bounded']['useful_read_fraction']:.4f}× | {s['fixed25']['useful_read_fraction']:.4f}× | {s['oracle25']['useful_read_fraction']:.4f}× | {100*s['dense_vs_metal']['max_relative']:.4f}% |"]
    reports += ['', 'These figures account for FP16 payload, the four query heads’ physical union, a shared page table, and 516 metadata bytes per page/KV head. The oracle is granted dense scores, so its payload ratio excludes metadata and its actual score-generation cost. These are useful-byte estimates. Physical bus transactions, cache hits, metadata construction and elapsed GPU time require a kernel.',
        '', '| Prompt | Bounded pages read before / after four-head union | Fixed 25% error p95 / worst | Oracle error p95 / worst |',
        '|---|---:|---:|---:|']
    for k,s in summaries.items():
        reports += [f"| {NAMES[k]} | {100*s['bounded']['average_individual_fraction']:.2f}% / {100*s['bounded']['average_union_fraction']:.2f}% | {100*s['fixed25']['p95_relative']:.2f}% / {100*s['fixed25']['max_attention_relative']:.2f}% | {100*s['oracle25']['p95_relative']:.2f}% / {100*s['oracle25']['max_attention_relative']:.2f}% |"]
    reports += ['', 'Relative errors compare the selected-page attention outputs to dense CPU outputs on the union actually loaded for each KV group. The oracle ranks full pages by their exact total softmax mass and always includes the first and latest page. It measures retained mass at its budget with those mandatory pages. Ranking by mass does not necessarily minimize attention-output error.',
        '', '## Quality and retrieval',
        '', 'All six instrumented public outputs matched their observer-disabled controls bit for bit over 128,256 FP32 logits. On the two previously archived fixtures, the prefix and both selected outputs also matched their frozen full-vocabulary hashes. CPU reconstruction used the on-device FP16 K and V words in logical token order, actual post-RoPE FP16 Q, and the same FP32 attention scale. It accumulated in FP64 and compared each head to the captured FP16 GPU output.',
        '']
    retrieval=summaries['retrieval32']['retrieval_control']
    reports += [f"The new fixture placed the single Yarrow-137 codeword at token 128 and asked for it at the end of the 32,768-token prefix. After the cue “is,” stock ranked the expected token “ copper” (ID {retrieval['expected']}) **{retrieval['stock_rank']}** of 128,256. Stock top ID was {retrieval['stock_top1']}. This tests retrieval by the dense model. The approximate approaches were compared in shadow on captured attention inputs. They did not feed their outputs through later layers or generate new logits.",
        '', '## Decision', '']
    needle=read(root/'analysis/retrieval32/fact-page.json')['1']
    reports[-2:-2]=[f"At the query predicting the gold answer, one dense attention head assigned {100*needle['max_mass']:.2f}% of its softmax probability to the 64-token page containing the fact (layer {needle['peak_layer']}, query head {needle['peak_query_head']}). Across all 256 layer/KV groups, the four-query union retained that page in {100*needle['group_fraction']['bounded']:.2f}% of bounded decisions, {100*needle['group_fraction']['fixed25']:.2f}% under the fixed budget, and {100*needle['group_fraction']['oracle25']:.2f}% under the oracle. Page mass includes every token on the page. It establishes local relevance, not causal responsibility for the chosen word.",'']
    if all(s['gate'] for s in summaries.values()):
        reports += ['The predeclared traffic and quality gates all passed. Qualify a separate opt-in Metal experiment with full model logits, retrieval tests, metadata construction, and advancing decode latency before changing any route.']
    else:
        reports += ['Keep exact FP16 attention. Check the per-fixture traffic, tolerance and baseline results above against the predeclared gate requiring at least 20% lower estimated bytes on each fixture. The tested summaries use coordinate extrema over fixed chronological pages. RefineKV instead uses clusters and expandable representatives. That design requires its own experiment and numerical contract.']
    reports += ['', 'The bound controls omitted mass at 0.5%, which bounds output L2 deviation by 1% of the maximum full value-vector norm in each query head. This is an absolute scale on the attention vector. Whole-model logits and greedy tokens require separate verification. Warmed throughput was outside this screen.',
        '', '## Reproduction', '',
        'Build the observer with prepare.py using the pinned source and six jars identified in ready.json. Run capture.py with legacy32, independent32 and retrieval32 under the project GPU lock. The third ledger uses the independent Sherlock Holmes IDs and the checkpoint tokenizer. Analyze each receipt with Python 3.14 and NumPy via offline.py all. Run review.py to produce this report. Each raw receipt hashes the logical FP16 snapshots, observed queries and attention outputs, controls, logits, and physical page map. Its corresponding archive folder is named by fixture.',
        '']
    (root/'findings.md').write_text('\n'.join(reports))
    names=('findings.md','protocol.md','Trace22.java','src/MetalGraph.java','prepare.py','fixture.py','capture.py','config.py','offline.py','needle.py','review.py','ready.json')
    paths={n:root/n for n in names}
    for p in (root/'retrieval-fixture').glob('*'): paths['retrieval-fixture/'+p.name]=p
    for k,p in captures.items():
        paths[k+'/raw-receipt.json']=p
        for f in ('input.json','pages.txt','java.log'): paths[k+'/'+f]=p.parent/f
        for q in (root/'analysis'/k).glob('*'): paths[k+'/'+q.name]=q
    hashes=''.join(sha(p)+'  '+name+'\n' for name,p in sorted(paths.items()))
    arch=root/'Step22-selective-capture-review.zip'
    with zipfile.ZipFile(arch,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in sorted(paths.items()): z.write(p,name)
        z.writestr('SHA256SUMS',hashes)
    with zipfile.ZipFile(arch) as z:
        assert z.testzip() is None
        for name,p in paths.items(): assert hashlib.sha256(z.read(name)).hexdigest()==sha(p)
    save(root/'packet.json',{'sha256':sha(arch),'bytes':arch.stat().st_size,'files':len(paths)+1,'archive':str(arch),
        'raw_bytes':sum(sum(file.stat().st_size for file in p.parent.glob('*.f16')) for p in captures.values()),
        'raw_folders':{k:str(p.parent) for k,p in captures.items()},
        'gate':all(s['gate'] for s in summaries.values())})
    print(root/'findings.md',arch,flush=True)
if __name__=='__main__': main()
