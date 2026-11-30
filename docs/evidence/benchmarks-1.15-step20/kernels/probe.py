"""Run the serialized paired stock / candidate paged-attention check and microbenchmark."""
from contextlib import ExitStack
from statistics import median
import subprocess
from common import *
fd=lockfd();check_tools();arms=packages();out=attempt('isolated')
def engine(stack, folder, seed, layout, arm):
    folder.mkdir()
    log=stack.enter_context((folder/'engine.log').open('w'))
    p=stack.enter_context(subprocess.Popen(java(arms[arm],folder,seed,layout,arm,'probe'), stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,pass_fds=(fd,)))
    def end():
        if p.poll() is None:
            try:p.stdin.write('stop\n');p.stdin.flush()
            except BrokenPipeError:pass
            try:p.wait(timeout=8)
            except subprocess.TimeoutExpired:p.kill();p.wait()
    stack.callback(end)
    line=p.stdout.readline().strip()
    if line!='READY':
        raise RuntimeError(f'{arm} startup failed: {(folder/"engine.log").read_text()[-1600:]}')
    return p
alltimings=[];groups=[];parity=[];results=[]
for seed in (1,2):
    for layout in (('linear','fragmented') if seed==1 else ('fragmented','linear')):
        print('Probe',seed,layout,flush=True)
        folder=out/f'{seed}-{layout}';folder.mkdir()
        with ExitStack() as stack:
            cporder=('stock','exact') if (seed==1)==(layout=='linear') else ('exact','stock')
            engines={arm:engine(stack,folder/arm,seed,layout,arm) for arm in cporder}
            stock=rows(folder/'stock/checks.csv');exact=rows(folder/'exact/checks.csv')
            assert len(stock)==len(exact)==644
            for a,b in zip(stock,exact,strict=True):
                assert a['keys']==b['keys'] and a['sha256']==b['sha256'] and a['values']==b['values']=='4096'
                assert a['split_keys']==b['split_keys']=='256' and a['groups_z']==b['groups_z']
            parity.append(dict(seed=seed,layout=layout,positions=len(stock),bitwise_values=len(stock)*4096,
                worst_absolute_cpu_error=max(float(r['max_abs_cpu_error']) for r in exact)))
            for first in (24574,32768,32896,33024,33152):
                paired=[]
                for rd in range(-1,6):
                    order=cporder if rd%2==0 else tuple(reversed(cporder));obs={}
                    for slot,arm in enumerate(order):
                        proc=engines[arm];proc.stdin.write(f'{first}\n');proc.stdin.flush()
                        reply=proc.stdout.readline().split()
                        if len(reply)!=3 or reply[0]!='TIME':
                            raise RuntimeError((folder/arm/'engine.log').read_text()[-1600:])
                        gpu,wall=map(int, reply[1:]); assert wall>=gpu>0
                        obs[arm]=gpu
                        alltimings.append(dict(seed=seed,layout=layout,occupied=first,round=rd,slot=slot+1,arm=arm,gpu_ns=gpu,wall_ns=wall,layers=2,advancing_calls=128))
                    if rd>=0:
                        ratio=obs['exact']/obs['stock'];paired.append(ratio)
                        groups.append(dict(seed=seed,layout=layout,occupied=first,round=rd,exact_gpu_ratio=ratio))
                results.append(dict(seed=seed,layout=layout,occupied=first,paired=6,exact_wins=sum(r<1 for r in paired),median_gpu_ratio=median(paired)))
            for p in engines.values():p.stdin.write('stop\n');p.stdin.flush()
            assert all(p.wait(timeout=30)==0 for p in engines.values())
        save(out/'timings.csv',alltimings);save(out/'pairs.csv',groups);save(out/'parity.csv',parity)
summary=dict(status='pass',attempt=str(out),cases=results,parity=parity,package=read(ROOT/'package/ready.json'))
write(out/'summary.json',summary);write(out.parent/'summary.json',summary)
