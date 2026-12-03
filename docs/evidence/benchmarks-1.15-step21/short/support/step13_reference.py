"""Validate the real checkpoint and interleave both engines and both prefix depths under a single inherited GPU lock."""
import argparse
from contextlib import ExitStack
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from score import logits,metrics

HERE=Path(__file__).resolve().parent
FIX=HERE/'fixtures'
TREATMENTS={'A':('nnjava',4096),'B':('llama',4096),'C':('nnjava',32768),'D':('llama',32768)}
ORDER=['ABDC','BCAD','CDBA','DACB','DACB','CDBA','BCAD','ABDC']
POSITIONS=[0,63,64,127]
MODEL=Path('/Users/larrymitchell/.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29')
BUILD=Path('/private/tmp/step13-20261128/context/build')
def utc():return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1<<22):h.update(block)
    return h.hexdigest()
def save(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')
def csvrows(path,rows):
    if rows:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
def existing(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def command(*args):return subprocess.check_output(list(args),text=True,stderr=subprocess.STDOUT).strip()

class Engine:
    def __init__(self,stack,args,log,lock):
        self.log=stack.enter_context(log.open('w'));self.args=list(map(str,args))
        self.proc=subprocess.Popen(self.args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,pass_fds=(lock,))
        stack.callback(self.close)
        self.response('ready')
    def response(self,prefix):
        for line in self.proc.stdout:
            if line.strip()==prefix or line.startswith(prefix+' '):return line.strip().split()
            self.log.write(line);self.log.flush()
        raise RuntimeError(f'Engine exited {self.proc.wait()} before {prefix}, see {self.log.name}')
    def send(self,word):
        self.proc.stdin.write(word+'\n');self.proc.stdin.flush()
        return self.response('result '+word)[2:]
    def run(self,word):
        x=list(map(int,self.send(word)))
        if len(x)!=129 or min(x)<=0 or sum(x[1:])>x[0]:raise ValueError('Invalid trajectory '+word)
        return x
    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write('quit\n');self.proc.stdin.flush();self.proc.wait(timeout=30)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                self.proc.kill();self.proc.wait()
        self.proc.stdin.close();self.proc.stdout.close()

def run(args):
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']);os.fstat(fd)
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    oracle=json.loads((FIX/'source.json').read_text());fixture=json.loads((FIX/'fixtures.json').read_text())
    build=args.build.resolve();meta=json.loads((build/'build.json').read_text())
    libllama=Path('/opt/homebrew/opt/llama.cpp/lib/libllama.dylib')
    libmetal=Path('/opt/homebrew/opt/ggml/libexec/libggml-metal.so')
    files=[(args.model,oracle['checkpoint_sha256']),(libllama,oracle['libllama.dylib_sha256']),(libmetal,oracle['libggml-metal.so_sha256']),
           (FIX/'tokens-4096.csv',fixture['short_sha256']),(FIX/'tokens-32768.csv',fixture['long_sha256']),
           (build/'native',meta['native_sha256']),(build/'nnjava-gguf-metal.jar',meta['public_sha256'])]
    for p,digest in files:
        if sha(p)!=digest:raise ValueError('Frozen digest mismatch: '+str(p))
    ids={}
    for depth in (4096,32768):
        rs=existing(FIX/f'tokens-{depth}.csv')
        if [int(r['position']) for r in rs]!=list(range(depth+128)):raise ValueError('Token order')
        ids[depth]=[int(r['input_token']) for r in rs]
    if ids[32768][-4223:]!=ids[4096][1:] or any(s.count(128000)!=1 or s[0]!=128000 for s in ids.values()):
        raise ValueError('Context inputs do not match')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip()
    meta.update(revision=revision,protocol_sha256=sha(HERE/'protocol.md'),start=utc(),order=ORDER,
                inputs={str(p):d for p,d in files},power=command('pmset','-g','custom'),supply=command('pmset','-g','batt'),
                os=command('sw_vers'),hardware=command('sysctl','-n','machdep.cpu.brand_string'),
                prior_ref_hashes={str(d):sha(FIX/f'prior-{d}.csv') for d in ids})
    save(out/'environment.json',meta)
    envrows=[]
    def mark(event):
        with (out/'events.txt').open('a') as f: print(utc(),event,file=f)
        print(utc(),event,flush=True)
    def conditions(stage):
        envrows.append(dict(time=utc(),stage=stage,thermal=command(build/'thermal'),vm_swap=command('sysctl','-n','vm.swapusage')))
        csvrows(out/'conditions.csv',envrows)
    def save_checks(checks):csvrows(out/'logit-agreement.csv',checks)
    with ExitStack() as stack:
        engines={};checks=[];cmds={};gates=[]
        # Eagerly prepopulate each complete KV once. The four processes subsequently wait on stdin.
        for treatment in 'BADC':
            name,depth=TREATMENTS[treatment];label=f'{name}-{depth}';folders=out/label;folders.mkdir()
            if name=='nnjava':
                cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-javaagent:'+str(build/'agent.jar'),
                     '-cp',meta['cp'],'ContextClient',args.model,FIX/f'tokens-{depth}.csv',folders,depth,meta['diagnostic']]
            else:cmd=[build/'native','context',args.model,FIX/f'tokens-{depth}.csv',folders,depth]
            cmds[treatment]=list(map(str,cmd));save(out/'commands.json',cmds);mark('building '+label)
            eng=Engine(stack,cmd,out/(label+'.log'),fd);engines[treatment]=eng;mark('prefix ready '+label)
            eng.run('capture')
            if name=='llama' and 'offloaded 33/33 layers to GPU' not in (out/(label+'.log')).read_text():
                raise ValueError('Native offload is incomplete')
            if {'nnjava','llama'}=={n for t,(n,d) in TREATMENTS.items() if t in engines and d==depth}:
                old={int(r['position']):r for r in existing(FIX/f'prior-{depth}.csv')}
                for pos in [depth-1]+[depth+k for k in POSITIONS]:
                    ref,rs=logits(out/f'llama-{depth}'/f'logits-{pos}.f32');nn,ns=logits(out/f'nnjava-{depth}'/f'logits-{pos}.f32')
                    row=metrics(ref,nn);row.update(depth=depth,position=pos,input_id=ids[depth][pos],native_sha256=rs,nnjava_sha256=ns,
                                                     native_reproduced=rs==old[pos]['llama_sha256'],nnjava_reproduced=ns==old[pos]['nnjava_sha256'])
                    checks.append(row)
                save_checks(checks)
                if any(r['verdict']!='PASS' or not r['native_reproduced'] or not r['nnjava_reproduced'] for r in checks):
                    raise ValueError('Frozen context numerical gate failed')
                gates.append(depth)
        if sorted(gates)!=[4096,32768]:raise ValueError('Both depths must pass')
        mark('all ten numerical gates passed')
        conditions('prewarm')
        for code in 'DCBA':engines[code].run('warm')
        records=[];steps=[]
        for block,order in enumerate(ORDER,1):
            conditions(f'before-{block}');mark(f'ordinary block {block} {order}')
            for slot,code in enumerate(order,1):
                name,depth=TREATMENTS[code];start=utc();x=engines[code].run('bench')
                records.append(dict(block=block,slot=slot,treatment=code,engine=name,depth=depth,tokens=128,start=start,end=utc(),total_ns=x[0]))
                steps.extend(dict(block=block,slot=slot,treatment=code,engine=name,depth=depth,position=depth+j,input_id=ids[depth][depth+j],wall_ns=t) for j,t in enumerate(x[1:]))
                csvrows(out/'trajectories.csv',records);csvrows(out/'steps.csv',steps)
        conditions('ordinary-complete');save(out/'ordinary-complete.json',dict(blocks=8,trajectories=32,tokens=4096,utc=utc()))
        # Native results are ordinary timestamps only. NN instrumentation is switched on after all ordinary measurements.
        mark('activating NN diagnostic bytecode after ordinary timing')
        for code in 'AC':engines[code].send('activate')
        controls=[]
        for repeat,order in enumerate(('AC','CA'),1):
            for segment,req in enumerate(('control','trace','control'),1):
                for code in order:
                    depth=TREATMENTS[code][1];x=engines[code].run(req)
                    controls.extend(dict(repeat=repeat,segment=segment,request=req,depth=depth,position=depth+k,wall_ns=x[k+1]) for k in POSITIONS)
                    csvrows(out/'diagnostic-controls.csv',controls)
        conditions('end');mark('complete')
    save(out/'completed.json',dict(utc=utc(),status='PASS'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=MODEL);p.add_argument('--build',type=Path,default=BUILD);p.add_argument('--out',required=True,type=Path)
    run(p.parse_args())
