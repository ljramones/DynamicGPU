"""Recalculate Step 20 isolated and replay results from the hardware ledgers."""
import argparse
from collections import Counter
from statistics import median
from common import *
def audit_isolated():
    root=ROOT/'results/isolated';summary=read(root/'summary.json');a=Path(summary['attempt'])
    windows=(24_574,32_768,32_896,33_024,33_152)
    visible=[*range(24_574,24_704),*range(32_768,33_282)];checks={}
    for seed in (1,2):
        for layout in ('linear','fragmented'):
            for arm in ('stock','exact'):
                rs=rows(a/f'{seed}-{layout}'/arm/'checks.csv')
                assert [int(r['keys']) for r in rs]==visible
                for v in rs:
                    n=int(v['keys'])
                    expect=(32769<=n<=32896) if arm=='stock' else (24575<=n<=24702 or 32769<=n<=33280)
                    assert int(v['groups_z'])==-(-n//256) and int(v['split_keys'])==256 and int(v['values'])==4096
                    assert v['shader']==('attn_decode_wave_128_full256' if expect else 'attn_decode_wave_128') and v['label']==('attention.decode.exact256' if expect else 'attention.decode')
                    checks[seed,layout,arm,n]=v['sha256']
    for seed in (1,2):
        for n in visible:
            assert len({checks[seed,l,a,n] for l in ('linear','fragmented') for a in ('stock','exact')})==1
    intervals=rows(a/'timings.csv')
    assert len(intervals)==2*2*len(windows)*7*2
    paired={}
    for seed in (1,2):
        for l in ('linear','fragmented'):
            for first in windows:
                cell=[r for r in intervals if int(r['seed'])==seed and r['layout']==l and int(r['occupied'])==first]
                index={(int(r['round']),r['arm']):r for r in cell};assert len(index)==14
                rs=[]
                for j in range(6):
                    stock,exact=index[j,'stock'],index[j,'exact']
                    assert {stock['slot'],exact['slot']}=={'1','2'}
                    assert all(int(x['layers'])==2 and int(x['advancing_calls'])==128 for x in (stock,exact))
                    rs.append(int(exact['gpu_ns'])/int(stock['gpu_ns']))
                assert Counter(index[j,'stock']['slot'] for j in range(6))==Counter({'1':3,'2':3})
                rec=next(v for v in summary['cases'] if v['seed']==seed and v['layout']==l and v['occupied']==first)
                assert median(rs)==rec['median_gpu_ratio'] and sum(v<1 for v in rs)==rec['exact_wins']
                paired.setdefault((l,first),[]).extend(rs)
    return dict(paired_cells=[dict(layout=l,occupied=first,median_ratio=median(rs),wins=sum(v<1 for v in rs),pairs=len(rs)) for (l,first),rs in sorted(paired.items())],
        positions_per_layout_seed=len(visible),output_halves_per_arm=len(visible)*4096*4,native_grid_dispatches_checked=len(checks),
        equal_between_layouts_and_packages=True,worst_cpu_error=max(x['worst_absolute_cpu_error'] for x in summary['parity']))
def audit_replay():
    summary=read(ROOT/'results/replay/summary.json');a=Path(summary['attempt']);rs=rows(a/'replay.csv')
    values=(33280,33025,33024,33023,32897,32896,32768,24703,24702,24577,24576,24575,24574,33280)
    assert len(rs)==56 and all(int(x['changed_fp16'])==0 and int(x['splits'])==-(-int(x['visible_keys'])//256) for x in rs)
    for arm in ('stock','exact'):
        for l in ('linear','fragmented'):
            assert [int(x['visible_keys']) for x in rs if x['arm']==arm and x['layout']==l]==list(values)
    for n in set(values):
        assert len({x['output_sha256'] for x in rs if int(x['visible_keys'])==n})==1
    assert 'PASS replay: six' in (a/'raw-mutation.log').read_text()
    return dict(full_public_updates=len(rs),fp16_values=len(rs)*4096,cross_package_and_layout_equal=True,raw_mutated_fp32_partial_cases=6)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['isolated','replay','both']);args=p.parse_args()
    parts={}
    if args.stage in ['both','isolated']:parts['isolated']=audit_isolated()
    if args.stage in ['both','replay']:parts['replay']=audit_replay()
    dest=ROOT/'results'/f'verified-{args.stage}.json';write(dest,parts)
    print(dest,json.dumps(parts),flush=True)
