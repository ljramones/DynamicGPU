"""Review step 23 checkpoint predictions on paired units and verify the compact packet."""
from collections import Counter, defaultdict
import csv, hashlib, json, math, zipfile
from pathlib import Path
from study import ROOT, MODELS,FIXTURES,cases,digest,read,lines,write,summary
def save_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def binom_p(a,b):
    n=a+b
    return min(1,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/(2**n)) if n else 1
def collect(scope):
    arms={};tokens={}
    for key in MODELS:
        flag=ROOT/'results'/scope/key/'latest.json'
        if not flag.exists():continue
        completed=read(flag);path=Path(completed['attempt']);report=completed['summary']
        assert digest(path/'summary.json')==completed['sha256']
        token_data=lines(path/'tokens.jsonl')
        tokens[key]=[(r['id'],r['prompt_ids'],r['choice_ids']) for r in token_data]
        for arm in report['scores']:
            p=lines(path/(arm+'.jsonl'));assert summary(p,scope)==report['scores'][arm];arms[arm]=(p,report)
    pythia_family=[key for key in ('pythia','loom','mhc') if key in tokens]
    if pythia_family:
        same_ids=all(tokens[key]==tokens[pythia_family[0]] for key in pythia_family)
    else:same_ids=None
    return arms,same_ids
def analyze(scope,arms):
    cases_by=defaultdict(list)
    for c in cases(scope):cases_by[(c['task'],c['pair'])].append(c)
    rows=[];item_deltas=[];pair_deltas=[]
    for a,b in [('pythia','loom'),('mhc','loom'),('pythia','mhc'),('loop2','loop4'),('loop4','loop8'),('loop2','loop8')]:
        if a not in arms or b not in arms:continue
        y,z=({r['id']:r for r in arms[k][0]} for k in (a,b))
        bytask=defaultdict(Counter)
        for (task,pair),cc in cases_by.items():
            k=bytask[task];xall=all(y[c['id']]['choice']==c['gold'] for c in cc)
            yall=all(z[c['id']]['choice']==c['gold'] for c in cc)
            change='both_pass' if xall and yall else 'both_fail' if not xall and not yall else 'corrected' if yall else 'spoiled'
            k[change]+=1
            pair_deltas.append(dict(scope=scope,baseline=a,candidate=b,task=task,pair=pair,change=change))
            for c in cc:
                id=c['id']; before=y[id]['choice']==c['gold'];after=z[id]['choice']==c['gold']
                change='both_pass' if before and after else 'both_fail' if not before and not after else 'corrected' if after else 'spoiled'
                k['items_'+change]+=1
                item_deltas.append(dict(scope=scope,baseline=a,candidate=b,task=task,id=id,gold=c['gold'],baseline_choice=y[id]['choice'],candidate_choice=z[id]['choice'],change=change))
        for task,k in bytask.items():
            rows.append(dict(scope=scope,baseline=a,candidate=b,task=task,pairs_both_pass=k['both_pass'],pairs_both_fail=k['both_fail'],pairs_corrected=k['corrected'],pairs_spoiled=k['spoiled'],items_corrected=k['items_corrected'],items_spoiled=k['items_spoiled'],paired_two_sided_p=binom_p(k['corrected'],k['spoiled'])))
    return rows,item_deltas,pair_deltas
def report():
    root=ROOT;ss=[];contrast=[];deltas=[];pairs=[];texts=[];files=[];tie_effects=[]
    controls=read(root/'meta/fixture.json')
    for scope in FIXTURES:
        arms,same=collect(scope)
        if not arms:continue
        if scope=='screen':assert len(arms)==6,'Primary screen requires all six arms'
        ss.append(scope)
        scope_titles={'screen':'Astra’s frozen 128-item probe','held':'Independent 96-item museum lookup','graded':'Post-screen LoopFormer calibration (64 items)'}
        direct_name,hop_name=('Immediate repetition','Literal one-hop binding') if scope=='graded' else ('Direct','Two-hop')
        portion=['## '+scope_titles[scope], '',
                 f'| Checkpoint | {direct_name} items | {direct_name} complete pairs | {hop_name} items | {hop_name} complete pairs | Tied best scores, first / second task |',
                 '|---|---:|---:|---:|---:|---:|']
        for arm in ('pythia','loom','mhc','loop2','loop4','loop8'):
            if arm not in arms:continue
            rr,s=arms[arm];v=s['scores'][arm]
            x,y=v['direct'],v['two_hop']
            for task in ('direct','two_hop'):
                groups=defaultdict(list)
                for row in rr:
                    if row['task']==task: groups[row['pair']].append(row)
                def top(row):return row['candidate_logits'][row['gold']]==max(row['candidate_logits'].values())
                tie_effects.append(dict(fixture=scope,arm=arm,task=task,
                    pairs_guaranteed=sum(all(top(z) and z['ties']==1 for z in pair) for pair in groups.values()),
                    pairs_possible=sum(all(top(z) for z in pair) for pair in groups.values())))
            portion.append(f"| {arm} | {x['correct']}/{x['items']} | {x['both_correct']}/{x['pairs']} | {y['correct']}/{y['items']} | {y['both_correct']}/{y['pairs']} | {x['tied_max']} / {y['tied_max']} |")
        rows,items,by_pair=analyze(scope,arms);contrast+=rows;deltas+=items;pairs+=by_pair
        portion+=['','| Compared checkpoint or passes | Task | Pairs corrected / spoiled | Items corrected / spoiled |','|---|---|---:|---:|']
        for r in rows:
            task_name=({'direct':'repetition','two_hop':'literal binding'}[r['task']] if scope=='graded' else r['task'])
            portion.append(f"| {r['baseline']} → {r['candidate']} | {task_name} | {r['pairs_corrected']} / {r['pairs_spoiled']} | {r['items_corrected']} / {r['items_spoiled']} |")
        if scope=='graded':
            portion+=['','This post-screen calibration uses immediate repetition and literal one-hop binding. It was designed after every original LoopFormer budget picked red on every item. These data measure behavior on easier inputs.']
        if same is not None:portion+=['',f"Pythia-family checkpoints had identical prompt and four completion token IDs on each item: {same}."]
        texts+=portion+['']
    for name,data in [('contrasts.csv',contrast),('item-changes.csv',deltas),('pair-changes.csv',pairs),('tie-sensitivity.csv',tie_effects)]:save_csv(root/name,data)
    text=['# Step 23 · Released model architecture screen','',
          'The M4 Max ran the public checkpoints on the frozen forced-choice lookup tasks. One independent unpadded prompt per forward pass, BF16 parameters, all final-position logits checked for finiteness, all four scores plus unrestricted top token retained. The packet’s oracle answered all 128 and the constant red baseline scored 32/128 with no complete pairs. Checkpoint trials measure answer quality. They do not reproduce authors’ training or throughput experiments.','']+texts+['## Implementation and numerical checks','',
          'The first Loom MPS run failed on the stock rectangular attention operation. A 100-wide query/key attention with 80-wide values returned 100 channels. The isolated adapter adds exactly 20 zero value channels, applies the authors’ unchanged mask, scale and strict-causal function, then takes the first 80 channels. The unmodified CPU model and an independent eager FP64 attention reference are retained as controls. Details of cross-backend anchor logits and margins are in the per-attempt records. The released weights were never edited.', '',
          '## Interpretation','',
          'A complete counterfactual pair requires both answers to follow the changed association. A model that repeats one color across a pair can get one item right. Item and pair-level changes are provided for every comparison. The Pythia group compares separately trained checkpoints, so gaps can reflect more than the intervention that defines the architecture. The three LoopFormer budgets run the same state dictionary with a uniform total step size of one. A larger budget can both fix and spoil answers.','',
          'The GPU executes model-author-provided math; on the reference MPS paths Loom and mHC compute vocabulary projections in FP32 from BF16 operands. Standard Pythia and LoopFormer retain their released forward behavior. There was no generation, token sampling, native Java port or calibrated latency benchmark. The small, templated probes restrict generalization. [LoomFormer](https://github.com/Caiyun-AI/LoomFormer) · [Released LoopFormer model](https://huggingface.co/armenjeddi/LoopFormer-3block-8iterations)']
    decision=read(Path('/private/tmp/step23/holdout-decision.json'))
    assert set(decision['selected'])==set(collect('held')[0]), 'Incomplete predeclared holdout'
    assert set(collect('graded')[0])=={'loop2','loop4','loop8'}
    write(root/'meta/heldout-decision.json',decision)
    text+=['','## Converter and checkpoint controls','']
    for scope in ['screen','held']:
        f=root/'results'/scope/'loom/latest.json'
        if not f.exists():continue
        anchor=read(Path(read(f)['attempt'])/'unmodified-cpu-anchors.json')
        fixtures=read(Path(read(f)['attempt'])/'rectangular-fixtures.json')
        text.append(f"On {scope}, unmodified CPU and adapted MPS had the same color choice at {sum(r['same_choice'] for r in anchor.values())}/{len(anchor)} anchor prompts. The largest observed absolute shift in a candidate logit was {max(r['max_delta'] for r in anchor.values()):.5f}. Across four seeded attention fixtures, the maximum absolute difference from the FP64 reference was {max(r['fp64_oracle_max_abs'] for r in fixtures):.5f}. The CPU controls use the original weights, model class, mask and rectangular value dimension.")
    text+=['','## Decisions from this campaign','']
    screened=collect('screen')[0];replicated=collect('held')[0]
    for scope,selected in [('frozen locker/parcel',screened),('independent museum',replicated)]:
        if set(('loom','pythia','mhc'))<=set(selected):
            pp=[selected[a][1]['scores'][a]['two_hop'] for a in ('loom','pythia','mhc')]
            text.append(f"On the {scope} task, Loom completed {pp[0]['both_correct']}/{pp[0]['pairs']} two-hop pairs, ordinary Pythia completed {pp[1]['both_correct']}, and the parameter-matched mHC model completed {pp[2]['both_correct']}.")
    text+=['','LoopFormer selected red on every frozen item at every pass budget. The follow-up calibration was designed after this observation. Its one-binding probe can distinguish depth budgets; it cannot establish an advantage for multi-hop reasoning. The architecture decision should rest on the unchanged original and independent fixtures, with graded calibration labeled separately.','',
           'The per-item unrestricted next-token ID and decoded text are additional controls. For example, on the original Loom direct task all four-choice labels were right, but only seven were the unrestricted top token. Any model-selection decision here concerns the specified readout. Test scaffolded generation or full answer strings directly before extending the claim to free-form question answering.']
    (root/'findings.md').write_text('\n'.join(text)+'\n')
    sources=['study.py','run.py','evaluate.py','loom_attention.py','download.py','review.py','protocol.md','findings.md','contrasts.csv','item-changes.csv','pair-changes.csv','tie-sensitivity.csv']
    for name in sources:files.append((root/name,name))
    for base in ('packet','meta','results','versions'):
        for p in sorted((root/base).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.stat().st_size<5_000_000:files.append((p,p.relative_to(root).as_posix()))
    if 'held' in ss:
        files +=[(FIXTURES['held'][0],'held-out/probe.jsonl'),(FIXTURES['held'][0].parent/'candidates.json','held-out/candidates.json')]
    if 'graded' in ss:
        files.extend((FIXTURES['graded'][0].parent/n,'graded/'+n) for n in ('probe.jsonl','candidates.json','freeze.json','build.py'))
    arch=root/'Step23-architecture-review.zip'
    hashes={name:digest(p) for p,name in files}
    with zipfile.ZipFile(arch,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,name in files:z.write(p,name)
        z.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())))
    with zipfile.ZipFile(arch) as z:
        assert len(z.namelist())==len(files)+1 and z.testzip() is None
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in hashes.items())
    write(root/'packet.json',dict(file=str(arch),sha256=digest(arch),members=len(files)+1,bytes=arch.stat().st_size,scopes=ss))
if __name__=='__main__':report()
