"""Independent scoring of stored full logits, provenance and compact delivery."""
import csv,json,hashlib,math,statistics,time,zipfile
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))

def main():
    s=read(R/'summary.json');out=Path(s['attempt']);raw=read(out/'logit-sha256.json');vals={}
    book=(R/'sources/pg1661.txt').read_bytes()
    saved={(int(r['window']),r['schedule']):r for r in rows(out/'scores.csv')}
    for j in range(8):
        base=400000+8000*j;target=np.frombuffer(book[base+128:base+1024],dtype=np.uint8)
        for k in ('hybrid2','fixed2','fixed1'):
            p=out/f'window-{j}-{k}.f32'
            assert sha(p)==raw[f'{j}-{k}']
            x=np.fromfile(p,dtype='<f4').reshape(896,256).astype('float64')
            a=x.max(axis=1);nll=a+np.log(np.exp(x-a[:,None]).sum(axis=1))-x[np.arange(896),target]
            rank=x.argmax(axis=1)
            v=saved[j,k];assert abs(float(v['ce'])-np.mean(nll))<1e-10 and int(v['correct'])==int((rank==target).sum())
            vals[j,k]=np.mean(nll)
    timing=rows(out/'timings.csv')
    for key in ['fixed2','hybrid2','fixed1']:
        assert abs(s['results'][key]['mean_wall_s']-statistics.mean(float(x['wall_ns'])*1e-9 for x in timing if x['schedule']==key))<1e-7
    d={k:read(R/'sources'/(k+'.json')) for k in ('branches','releases','issues','hf-hustvl','hf-umolt','hf-umolt2','hf-moltransformer')}
    source_info=dict(lookup_date_utc='2026-11-30',official_repo='https://github.com/hustvl/MoLT',
        revision='1313b83adf05f666726bf009014f5f50ae345b23',paper='https://arxiv.org/pdf/2611.34923',
        branches=[x['name'] for x in d['branches']], github_releases=len(d['releases']),github_issues=len(d['issues']),
        hf_hustvl_models=[x['id'] for x in d['hf-hustvl']],
        hf_name_search_results={k:[x['id'] for x in d[k]] for k in ('hf-umolt','hf-umolt2','hf-moltransformer')},
        github_weight_files=[t['path'] for t in read(R/'sources/gh-tree.json')['tree'] if t['path'].endswith(('.safetensors','.pt','.pth','.bin','.onnx','.gguf','.ckpt'))],github_tree_entries=len(read(R/'sources/gh-tree.json')['tree']), github_tags=len(read(R/'sources/gh-tags.json')), broader_hub_search_count=len(read(R/'sources/hf-molt.json')),qualified_paper_weights=False,
        scope='Author organization hub, full public git file tree, GH releases/branches/issues and architecture name queries. No exact held-out Table 6 token windows supplied.')
    (R/'weight-availability.json').write_text(json.dumps(source_info,indent=2)+'\n')
    f=s['results']['fixed2'];h=s['results']['hybrid2'];c=rows(out/'correctness.csv')
    good=[r for r in c if r['negative_control']=='False'];neg=[r for r in c if r['negative_control']=='True'];assert len(good)==56 and len(neg)==16
    pp=f['ppl'];hp=h['ppl']
    text=['# U-MoLT fixed-prompt recurrence and trained local control','',
          'The available release supports a causal correctness test. Its public weight inventory does not contain the separately trained dense-feedback, detached-gradient S-size checkpoint used for the paper’s Table 6. The published configuration reproduces Table 2 method (26), whose placement and training objective differ. The locally trained numerical and timing results below therefore apply to a separate 47,504-parameter model. [Official implementation](https://github.com/hustvl/MoLT/tree/1313b83adf05f666726bf009014f5f50ae345b23) · [Paper, §4.4 and Appendix B](https://arxiv.org/pdf/2611.34923) · [Dated checkpoint inventory](weight-availability.json)','',
          '## What single traversal reproduces','',
          'Each encoder pass restarts from the token embedding. The feedback key and value bank contains final normalized encoder states at strictly earlier sequence positions. Same-token depth slots come from the current encoder traversal; each decoder layer reads its own projected encoder states up to and including the current position. Both sets share one attention normalization at a feedback reader. After hybrid two-loop prefill, the final normalized prompt outputs become the frozen memory and decoder-KV source. Non-feedback layers also keep their current-loop sequence KV from the final prompt pass. Each continuation token then costs one encoder traversal and one decoder traversal.',
          '',f'All {len(good)} equality checks and {len(neg)} deliberately different controls passed on the upstream eager PyTorch blocks. The largest absolute discrepancy in the positive checks was {max(float(r["max_abs"]) for r in good):.3g} (FP64 internals and FP32 public logits). Two seeds covered dense and sparse feedback, batched tokens and all eight suffix offsets after a six-token fixed prompt. For empty-cache recurrence the reference depth was T+1. For a frozen prompt the continuation at offset m matched a parallel suffix unroll at m+2. The wrong-prefix and ordinary two-loop controls diverged as expected. Changing current/future previous-loop memory left the current output invariant; the next token observed the change. [All checks](correctness.csv)','',
          '## Local control with trained weights','',
          'We trained one byte-level U-MoLT on 163,840 next-byte targets sampled from one disjoint range of the archived Sherlock Holmes text. A single final checkpoint supplied every schedule. All eight fixed holdout windows were unseen byte ranges from the same book. Each used 128 prompt bytes and 896 scored continuation bytes. Inference used eager FP32 on one M4 Max CPU thread, with prefill, 895 cached steps and complete 256-way logits in the timer. Score computation and disk writes were outside the timer. The fixed two-loop baseline used per-loop caches and only the final decoder. Each window received AB and BA for fixed2 and hybrid2, with the opening order balanced across windows. The fixed1 control was measured afterwards.',
          '', '| Schedule | Mean CE, nats/byte | Byte PPL | Top-byte correct / 7,168 | Mean seconds/window |', '|---|---:|---:|---:|---:|']
    for k in ('fixed2','hybrid2','fixed1'):
        a=s['results'][k];text.append(f"| {k} | {a['ce']:.6f} | {a['ppl']:.5f} | {a['correct']:,} | {a['mean_wall_s']:.4f} |")
    text+=['',f"Hybrid2 changed perplexity by {hp-pp:+.5f} and wall time by {-100*s['fixed2_hybrid2_fraction_saved']:+.1f}%. It won {s['fixed2_hybrid2_pairs_faster']}/16 timing pairs, with {s['changed_top']} changed highest-scoring bytes ({s['recovered']} fixed errors corrected, {s['spoiled']} fixed successes lost). The fixed-1 result is a single-pass ablation on the same loop-trained weights. A corpus-frequency unigram scored {s['unigram_ppl']:.3f} PPL. Timing variation describes this Python CPU implementation. FP32 byte PPL does not transfer numerically to the paper’s large subword vocabulary or H20 kernel timings.",
          '',f"Supervised loss averaged {s['training_loss_first20']:.4f} over the first 20 updates and {s['training_loss_last20']:.4f} over the final 20. The full local checkpoint hash is `{s['sha_checkpoint']}`. An independent NumPy scorer verified all 24 full-logit arrays and 7,168 targets per schedule. [Protocol](protocol.md) · [Per-window scores](scores.csv) · [Paired timings](timings.csv) · [Training trajectory](training.csv)",
          '', '## Decision','',
          'Keep the hybrid schedule as a research implementation. The local test establishes causality and numerical equivalence to the stated deep reference under fixed prompt boundaries. A larger implementation decision still needs the authors’ trained Table 6 weights and evaluation windows, or an independently trained larger checkpoint with representative language and reasoning workloads.']
    text=[line.replace('Both sets share one attention normalization at a feedback reader.','Sequence and current-depth contributions share one attention normalization at a feedback reader.') for line in text]
    window_deltas=[vals[j,'hybrid2']-vals[j,'fixed2'] for j in range(8)]
    text.extend(['',f"Window-level cross entropy rose in {sum(d>0 for d in window_deltas)}/8 held-out windows, with a range of {min(window_deltas):+.6f} to {max(window_deltas):+.6f} nats per byte. [Changed top-byte ledger](changed-top-bytes.csv)"])
    plain_valid=(R/'plain-summary.json').is_file()
    if plain_valid:
        b=read(R/'plain-summary.json');bd=Path(b['attempt'])
        bx=rows(bd/'scores.csv')
        for j in range(8):
            v=book[400128+8000*j:401024+8000*j]
            target=np.frombuffer(v,dtype=np.uint8)
            pp=bd/f'window-{j}-plain.f32'
            assert sha(pp)==read(bd/'logit-sha256.json')[pp.name]
            x=np.fromfile(pp,dtype='<f4').reshape(896,256).astype('float64');mx=x.max(1)
            ce=float(np.mean(mx+np.log(np.exp(x-mx[:,None]).sum(1))-x[np.arange(896),target]))
            assert abs(ce-float(bx[j]['ce']))<1e-10 and int((x.argmax(1)==target).sum())==int(bx[j]['correct'])
        text.extend(['','## Independently trained ordinary decoder','',
                     f"The ordinary decoder has {b['parameters']:,} unique weights, 176 fewer than U-MoLT (0.37%). It saw the identical 163,840 training targets in identical minibatches and the same held-out windows. A four-layer causal decoder with one pass scored **{b['ppl']:.5f} byte PPL**, against **{h['ppl']:.5f}** for hybrid U-MoLT and **{f['ppl']:.5f}** for fixed2. The conventional decoder got {b['correct']:,}/7,168 targets correct. It took {b['mean_wall_s']:.4f} seconds per 128+895-step window in a separate CPU process. Each ordinary cache matched its parallel reference and passed future-token perturbation controls both before and after training. One seed and one book leave architecture rankings uncertain; U-MoLT’s supervised second loop also uses more training compute.",
                     '', '[Matched conventional protocol](plain-protocol.md) · [Per-window ordinary scores](plain/scores.csv) · [Independent training receipt](plain/summary.json)'])
    (R/'findings.md').write_text('\n'.join(text)+'\n')
    files={p.name:p for p in [R/'findings.md',R/'protocol.md',R/'ready.json',R/'weight-availability.json',R/'schedules.py',R/'correctness.py',R/'run.py',R/'review.py',R/'summary.json']}
    files.update({p.name:p for p in out.iterdir() if p.suffix!='.f32'})
    files['changed-top-bytes.csv']=R/'changed-top-bytes.csv'
    files['reproduce.md']=R/'reproduce.md'
    if plain_valid:
        files['frozen-v1/run.py']=R/'frozen-v1/run.py'
        for n in ('plain.py','plain-ready.json','plain-protocol.md','dispatcher.json'): files[n]=R/n
        files.update({'plain/'+p.name:p for p in bd.iterdir() if p.is_file() and p.suffix!='.f32'})
    for p in (R/'sources').glob('*.json'):files['public-source-lookups/'+p.name]=p
    pack=R/'Step23-molt-review.zip'
    with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n,p in sorted(files.items()):z.write(p,n)
        z.writestr('SHA256SUMS',''.join(sha(p)+'  '+n+'\n' for n,p in sorted(files.items())))
    with zipfile.ZipFile(pack) as z:
        assert z.testzip() is None
        for n,p in files.items():assert hashlib.sha256(z.read(n)).hexdigest()==sha(p)
    receipt=dict(archive=str(pack),bytes=pack.stat().st_size,sha256=sha(pack),members=len(files)+1,raw_path=str(out),raw_full_logits=32 if plain_valid else 24,plain_scored=plain_valid,official_checkpoint_available=False)
    (R/'packet.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt)
if __name__=='__main__':main()
