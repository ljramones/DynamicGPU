"""Compare Step20 and Step21 through ordinary dispatch, profiled stages and mutable public replay."""
import csv,json,os,sys,subprocess,tempfile,hashlib
from pathlib import Path
from statistics import median
from contextlib import ExitStack
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def write(p,data):p.write_text(json.dumps(data,indent=2)+'\n')
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def save(p,data):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,data[0].keys());w.writeheader();w.writerows(data)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def lockfd():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    p=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd),p.stat())
    return fd
def main(kind):
    assert kind in ['exact4','group4'];fd=lockfd()
    for p,h in read(ROOT/'probe-ready.json')['files'].items():assert sha(p)==h,p
    pkg=ROOT/'packages'/('only4' if kind=='exact4' else 'two4')
    for stem,h in read(pkg/'ready.json').items():assert sha(pkg/(stem.split('_')[0]+'.json'))==h
    arms=read(pkg/'arms.json')
    for p,h in read(pkg/'artifacts.json').items():assert sha(p)==h,p
    parent=ROOT/'results'/kind;parent.mkdir(parents=True,exist_ok=True)
    out=parent/f'attempt-{len(list(parent.glob("attempt-*")))+1}';out.mkdir()
    timings=[];pairs=[];oracle=[];replay=[]
    rawcp=[str(Path('/private/tmp/step20-kernels/classes')),*arms['exact'],*read('/private/tmp/step20-kernels/testcp.json')]
    with (out/'raw-mutable.log').open('w') as f:subprocess.run(['java','--enable-native-access=ALL-UNNAMED','-cp',':'.join(rawcp),'org.dynamisengine.gpu.primitives.Step19ReplayMain'],check=True,stdout=f,stderr=subprocess.STDOUT,pass_fds=(fd,))
    if kind=='group4':
        with (out/'group-mutable.log').open('w') as f:
            subprocess.run(['java','--enable-native-access=ALL-UNNAMED','-cp',':'.join([str(pkg/'tests'),*rawcp]),'org.dynamisengine.gpu.primitives.Step21HeadReplay'],check=True,stdout=f,stderr=subprocess.STDOUT,pass_fds=(fd,))
    def command(arm,folder,seed,layout,mode):
        return ['java','--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',':'.join([str(ROOT/'classes'),*arms[arm]]),'org.dynamisengine.gpu.primitives.Step21Probe',str(folder),str(seed),layout,arm,mode,kind]
    for seed in (1,2):
        for layout in (('linear','fragmented') if seed==1 else ('fragmented','linear')):
            order=('stock','exact') if (seed==1)==(layout=='linear') else ('exact','stock')
            group=out/f'{seed}-{layout}';group.mkdir();print('layout',seed,layout,flush=True)
            with ExitStack() as stack:
                engines={}
                for arm in order:
                    folder=group/arm;folder.mkdir()
                    log=stack.enter_context((folder/'log').open('w'))
                    p=subprocess.Popen(command(arm,folder,seed,layout,'probe'),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,pass_fds=(fd,))
                    def cleanup(proc):
                        if proc.poll() is None:proc.terminate()
                        proc.wait(timeout=15)
                    stack.callback(cleanup,p);engines[arm]=p
                    if p.stdout.readline().strip()!='READY':raise RuntimeError(str(folder)+' '+(folder/'log').read_text()[-1500:])
                stock=rows(group/'stock/checks.csv');cand=rows(group/'exact/checks.csv');assert len(stock)==len(cand)==130
                for i,(a,b) in enumerate(zip(stock,cand)):
                    assert int(a['keys'])==int(b['keys'])==4096+i
                    assert a['sha256']==b['sha256'] and a['values']==b['values']=='4096',(i,a,b)
                oracle.append(dict(seed=seed,layout=layout,keys=len(stock),values=len(stock)*4096,max_abs_cpu_error=max(float(r['max_abs_cpu_error']) for r in cand)))
                # Ordinary first/last bracket sparse profile rounds in each layout; each mode independently counterbalanced.
                modes=['ordinary','profile','ordinary','profile','ordinary','profile','ordinary','profile','ordinary','profile','ordinary','profile','ordinary','profile']
                for i,mode in enumerate(modes):
                    rd=i//2-1;armsOrder=order if rd%2==0 else order[::-1];obs={}
                    for slot,arm in enumerate(armsOrder):
                        proc=engines[arm];proc.stdin.write(mode+' 4096\n');proc.stdin.flush();values=proc.stdout.readline().split()
                        if len(values)!=5 or values[0]!='TIME':raise RuntimeError((group/arm/'log').read_text()[-1500:])
                        gpu,wall,main,combine=map(int,values[1:]);assert wall>=gpu>0 and ((main>0 and combine>0) if mode=='profile' else main==combine==0)
                        obs[arm]=(gpu,main,combine,wall)
                        timings.append(dict(seed=seed,layout=layout,mode=mode,paired_round=rd,slot=slot+1,arm=arm,wall_ns=wall,gpu_ns=gpu,main_ns=main,combine_ns=combine,layers=2,calls=128))
                    if rd>=0:
                        a,b=obs['stock'],obs['exact'];pairs.append(dict(seed=seed,layout=layout,mode=mode,round=rd,gpu_ratio=b[0]/a[0],main_ratio=b[1]/a[1] if a[1] else None,combine_ratio=b[2]/a[2] if a[2] else None))
                for p in engines.values():p.stdin.write('stop\n');p.stdin.flush()
                for p in engines.values():assert p.wait(timeout=15)==0
            save(out/'timings.csv',timings);save(out/'pairs.csv',pairs)
            if seed==1:
                for arm in order:
                    dest=group/(arm+'-replay');dest.mkdir()
                    with (dest/'log').open('w') as f:subprocess.run(command(arm,dest,seed,layout,'replay'),stdout=f,stderr=subprocess.STDOUT,check=True,pass_fds=(fd,))
                    rs=rows(dest/'replay.csv');assert len(rs)==8 and all(int(v['changed_fp16'])==0 for v in rs)
                    replay.extend(rs)
                a=rows(group/'stock-replay/replay.csv');b=rows(group/'exact-replay/replay.csv')
                assert all(x['output_sha256']==y['output_sha256'] for x,y in zip(a,b,strict=True))
    save(out/'oracle.csv',oracle);save(out/'replays.csv',replay)
    aggregate=[]
    for layout in ['linear','fragmented']:
        for mode in ['ordinary','profile']:
            rr=[v for v in pairs if v['mode']==mode and v['layout']==layout]
            assert len(rr)==12
            entry=dict(layout=layout,mode=mode,pairs=12,wins=sum(x['gpu_ratio']<1 for x in rr),median_gpu_ratio=median(x['gpu_ratio'] for x in rr))
            if mode=='profile':entry.update(median_main_ratio=median(x['main_ratio'] for x in rr),median_combine_ratio=median(x['combine_ratio'] for x in rr))
            aggregate.append(entry)
    result=dict(kind=kind,status='pass',attempt=str(out),package_sha256=sha(pkg/'provenance.json'),parity=oracle,replay_comparisons=len(replay),timings=aggregate,group_extra_raw_mutations=6 if kind=='group4' else 0,raw_mutations=6)
    write(out/'summary.json',result);write(parent/'summary.json',result)
    print(json.dumps(result),flush=True)
if __name__=='__main__':main(sys.argv[1])
