"""Write architecture interpretation using accepted full runs and the independent logits audit."""
from pathlib import Path

from deliver import GROUPS, ROOT, load
from pair_audit import audit, read


def main():
    arch = GROUPS['architectures']
    order = ('pythia', 'mhc', 'loom')
    scores, anchors, contrasts = {}, {}, {}
    for scope, fixture in [('screen', arch/'packet/probe.jsonl'), ('held', ROOT/'held-out/probe.jsonl')]:
        attempts = {m: Path(load(arch/'results'/scope/m/'latest.json')['attempt']) for m in order}
        scores[scope] = {m: load(d/'summary.json')['scores'][m] for m, d in attempts.items()}
        anchors[scope] = load(attempts['loom']/'unmodified-cpu-anchors.json')
        _, raw = audit(read(fixture), {m: d/(m+'.jsonl') for m, d in attempts.items()})
        contrasts[scope] = {r['first']: r for r in raw if r['second']=='loom' and r['task']=='two_hop'}
    for scope,s in scores.items():
        assert s['loom']['two_hop']['both_correct'] > max(s[m]['two_hop']['both_correct'] for m in ('pythia','mhc'))
    counts = [[scores[scope][m]['two_hop']['both_correct'] for m in ('loom','pythia','mhc')] for scope in ('screen','held')]
    labels = ['original','independent']
    text = ['### Which architecture to pursue','']
    for i,(scope,cs) in enumerate(zip(('screen','held'),counts)):
        x=scores[scope]['loom']['two_hop'];n=x['pairs'];z=contrasts[scope]['mhc']
        text.append(f"On the {labels[i]} two-hop probe, Loom completed {cs[0]}/{n} counterfactual pairs, ordinary Pythia {cs[1]}/{n}, and parameter-matched mHC {cs[2]}/{n}. Relative to mHC, Loom corrected {z['pairs_corrected']} complete pairs and spoiled {z['pairs_spoiled']}. The correct answer was Loom’s highest-scoring token over its entire vocabulary on {x['unrestricted_gold']}/{x['items']} individual questions.")
        text.append('')
    a=[r for rows in anchors.values() for r in rows.values()]
    assert len(a)==16 and all(x['qualified'] for x in a)
    text += [f"The initial Loom MPS attempt produced no scored example. The observed PyTorch attention path returned 100 output channels for 80-channel values. The adapter zero-pads the values and retains the original 80 output channels. The authors’ untouched CPU forward chose the same answer on {sum(x['same_choice'] for x in a)}/{len(a)} actual checkpoint prompts across the two fixtures. The largest four-choice logit difference on these anchors was {max(x['max_delta'] for x in a):.4f}. The rectangular attention operator also passed comparisons with FP64 on four synthetic tensor sizes.",'',
             'Loom earns a reference inference prototype in NNJava. Start with one layer’s matrix-state read/write, then compare cached incremental logits to the full-prefix reference. The released 2.8B configuration uses 64 slots of width 80, 32 layers and a configured context length of 2,048. At BF16 the previous-position matrices alone have a logical size of 320 KiB per sequence across the layers. Measure resident cache bytes, prefill latency and advancing decode latency on identical prompts before committing to custom GPU kernels. Longer contexts and unconstrained answer quality need separate evidence. [Released reference implementation](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B) · [LoomFormer paper](https://arxiv.org/abs/2611.30634)','',
             'On the original tasks LoopFormer chose red in all 128 cases at every pass count. On the easier literal-binding task, two → four passes corrected 13 individual answers and spoiled none. Four → eight corrected two and spoiled five. A future adaptive-depth experiment should keep both counts and use tasks the checkpoint can sometimes solve. This 278M model tests the effect of depth within one trained checkpoint. Absolute comparisons to the 2.8B models also change parameter count and training. [Released LoopFormer checkpoint](https://huggingface.co/armenjeddi/LoopFormer-3block-8iterations)']
    (ROOT/'architecture-decision.md').write_text('\n'.join(text)+'\n')
    (ROOT/'headline.md').write_text(
        'Advance the four-user packed append to NNJava integration. It saved 0.44–0.56 seconds to first logits on two 32K documents and preserved all 192 checked vocabulary vectors bit for bit. '
        f'LoomPythia earned the first architecture prototype with {counts[0][0]}/32 and {counts[1][0]}/24 complete two-hop pairs. '
        'LoopFormer’s pass count helped on easier inputs. The causal MoLT schedule worked on a small locally trained model and still needs representative trained weights for a larger inference decision.\n')


if __name__=='__main__':
    main()
