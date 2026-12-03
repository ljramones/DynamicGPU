from pathlib import Path
from statistics import median
import csv
import json
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def read(p):return json.loads(Path(p).read_text())
def evaluate(root):
    probe=read(root/'results/isolated/summary.json');a=Path(probe['attempt'])
    replay=read(root/'results/replay/summary.json');assert replay['raw_replay_mutations']==8
    assert 'PASS replay: eight' in (Path(replay['attempt'])/'raw-mutation.log').read_text()
    rr=rows(Path(replay['attempt'])/'replay.csv')
    assert len(rr)==56 and all(int(r['changed_fp16'])==0 for r in rr)
    for n in {r['visible_keys'] for r in rr}:assert len({r['output_sha256'] for r in rr if r['visible_keys']==n})==1
    cov=list(range(24574,24704))+list(range(32768,33282));digest={}
    for seed in (1,2):
        for layout in ('linear','fragmented'):
            for arm in ('stock','exact'):
                checks=rows(a/f'{seed}-{layout}'/arm/'checks.csv')
                assert [int(r['keys']) for r in checks]==cov
                for r in checks:
                    n=int(r['keys']);full=24575<=n<=24702 or 32769<=n<=33280
                    assert r['shader']==('attn_decode_wave_128_full256' if full else 'attn_decode_wave_128')
                    assert int(r['groups_z'])==-(-n//256) and int(r['split_keys'])==256
                    digest[seed,layout,arm,n]=r['sha256']
        for n in cov:assert len({digest[seed,l,a,n] for l in ('linear','fragmented') for a in ('stock','exact')})==1
    timing=rows(a/'timings.csv'); totals=[];domains=[]
    assert len(timing)==168
    for l in ('linear','fragmented'):
        ratios=[]
        for seed in (1,2):
            for j in range(6):
                acc={}
                for arm in ('stock','exact'):
                    window=[r for r in timing if (r['arm'],r['layout'],int(r['seed']),int(r['round']))==(arm,l,seed,j)]
                    assert sorted(int(r['occupied']) for r in window)==[32896,33024,33152]
                    assert len(set(r['slot'] for r in window))==1
                    acc[arm]=sum(int(r['gpu_ns']) for r in window)
                ratio=acc['exact']/acc['stock']; ratios.append(ratio)
                totals.append(dict(layout=l,seed=seed,round=j,extended_exact_gpu_ns=acc['stock'],literal64_gpu_ns=acc['exact'],ratio=ratio))
        med=median(ratios);wins=sum(x<1 for x in ratios)
        domains.append(dict(layout=l,pairs=12,wins=wins,median_ratio=med,admit=med<=0.97 and wins>=10))
    result=dict(status='complete',isolated_halves_per_arm=len(cov)*4096*4,actual_grid_and_cross_layout_pass=True,mutable_replay=replay,
            domains=domains,screen_pass=all(d['admit'] for d in domains),per_seed_round=totals)
    return result
