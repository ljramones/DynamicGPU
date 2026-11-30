"""Untimed audit of public Metal pipeline, geometry and full logits at each advancing position."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
K = Path('/private/tmp/step21-kernels/packages')
L = Path('/private/tmp/step20-model')
F = Path('/private/tmp/nnjava-step14-4k/repo/benchmarks/step13-context/fixtures')
MODEL = Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
def read(p):
    return json.loads(p.read_text())
def rows(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj):
    p.write_text(json.dumps(obj,indent=2)+'\n')
def main():
    fixture,pkgname,modes_arg,policy=sys.argv[1:]
    depth,token,hashes={
        'short4': (4096,F/'tokens-4096.csv',Path('/private/tmp/step19-model/results/control4/hashes.csv')),
        'edge4': (4095,ROOT/'fixtures/edge4.csv',None),
        'legacy32': (32768,L/'fixtures/legacy32.csv',L/'results/legacy32/hashes.csv'),
        'independent32': (32768,L/'fixtures/independent32.csv',L/'results/independent32/hashes.csv')
    }[fixture]
    modes=list(map(int,modes_arg.split('-'))) if modes_arg!='clean' else [-1]
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd),lock.stat())
    pkg=(K/pkgname).resolve()
    assert pkg.parent==K and policy in {'base','exact4','group4','late32','exact4-late32','group4-late32'}
    cp=read(pkg/'arms.json')['exact']
    pins=read(pkg/'artifacts.json')
    if isinstance(pins,dict) and 'sha256' in pins and isinstance(pins['sha256'],dict):pins=pins['sha256']
    for p in cp:
        assert pins[p]==sha(Path(p)),p
    build=read(HERE/'build.json')
    for p,h in build['inputs'].items():assert sha(Path(p))==h,p
    name=f'{pkgname}-{fixture}-{modes_arg}'
    out=ROOT/'results/dispatch'/name
    out.mkdir(exist_ok=True,parents=True)
    path=out/f'attempt-{len(list(out.glob("attempt-*")))+1}'
    path.mkdir(); ledger=path/'dispatches.csv'
    cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-Ddynamisgpu.metal.library='+str(HERE/'libstep21observe.dylib'),
         '-cp',':'.join([str(HERE/'classes'),*cp]),'Observe',str(MODEL),str(token),str(depth),str(ledger),','.join(map(str,modes))]
    write(path/'input.json',dict(cmd=cmd,policy=policy,token_sha256=sha(token),jar_sha256={p:pins[p] for p in cp},build_sha256=sha(HERE/'build.json'),prior=sha(hashes) if hashes else None))
    with (path/'stdout.log').open('w') as f:
        subprocess.run(cmd,pass_fds=(fd,),stdout=f,stderr=subprocess.STDOUT,check=True)
    expected={}
    if hashes:
        expected={int(r['position']):r['sha256'] for r in rows(hashes) if r['fork']=='1' and r['arm']=='stock'}
    elif pkgname!='bench' or modes!=[0,1,0]:
        base=ROOT/'results/dispatch/bench-edge4-0-1-0/summary.json'
        br=read(base)
        p=Path(br['attempt'])/'dispatches.csv'
        assert br['passed'] and sha(p)==br['ledger_sha256'],'edge oracle'
        expected={int(r['input_position']):r['sha256'] for r in rows(p) if r['pass']=='0'}
    tracked=rows(ledger);ntokens=len(rows(token))
    assert len(tracked)==len(modes)*(ntokens-depth+1)
    results=[]
    for j,mode in enumerate(modes):
        trace=[t for t in tracked if int(t['pass'])==j]
        assert len(trace)==ntokens-depth+1
        summary=dict(ordinary=0,exact=0,head2=0,combine=0)
        for off,t in enumerate(trace):
            pos=depth-1+off;key=pos+1
            assert int(t['mode'])==mode and int(t['input_position'])==pos,t
            if not hashes and pkgname=='bench' and modes==[0,1,0] and j==0:expected[pos]=t['sha256']
            assert t['sha256']==expected[pos],(fixture,j,pos,t['sha256'],expected[pos])
            if off==0:continue
            fast=(24575<=key<=24702 or 32769<=key<=32896)
            use4=mode in (1,3) or (mode<0 and 'exact4' in policy)
            use32=mode in (2,3) or (mode<0 and 'late32' in policy)
            group=4097<=key<=4224 and (mode==4 or (mode<0 and 'group4' in policy))
            fast=fast or (use4 and 4097<=key<=4224) or (use32 and 32897<=key<=33280)
            active='head2' if group else 'exact' if fast else 'ordinary'
            width=128 if key<=4096 else 256
            parts=(key+width-1)//width
            grid=(16 if group else 8)*parts
            for stage in ('ordinary','exact','head2','combine'):
                n=int(t[stage]);assert n==(32 if stage in (active,'combine') else 0),(t,active)
                summary[stage]+=n
            vals=[int(t[a]) for a in ('visible_keys','split_keys','partitions','workgroups_per_layer','threads_per_group','all_dispatches')]
            assert vals==[key,width,parts,grid,128,418],(vals,key)
        results.append(dict(mode=mode,vectors=len(trace),**summary))
    info=dict(passed=True,fixture=fixture,package=pkgname,policy=policy,passes=results,attempt=str(path),ledger_sha256=sha(ledger))
    write(path/'summary.json',info);write(out/'summary.json',info);print(info,flush=True)
if __name__=='__main__':main()
