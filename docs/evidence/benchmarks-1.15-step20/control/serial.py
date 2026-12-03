"""Run the frozen Step 20 hardware stages serially with the DynamisGPU shared lock."""
from datetime import datetime, timezone
from pathlib import Path
import fcntl, hashlib, json, os, subprocess, sys, tempfile, time
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/execution'
def stamp():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(p.read_text())
def store(p, value):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def ago():return time.monotonic()
def run(name,item):
    cmd=item['command']
    with (Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);fd=lock.fileno()
        env=dict(os.environ,DYNAMISGPU_BENCHMARK_LOCK_FD=str(fd),PYTHONDONTWRITEBYTECODE='1')
        num=len(list(OUT.glob(name+'-*.json')))+1
        rec=OUT/f'{name}-{num}.json';log=rec.with_suffix('.log')
        data=dict(stage=name,command=cmd,start=stamp(),ready=item['ready'],lock=lock.name,script_sha256=hashlib.sha256(Path(cmd[2]).read_bytes()).hexdigest())
        store(rec,data);print(stamp(),name,'start',flush=True)
        with log.open('wb') as f:
            result=subprocess.run(cmd,env=env,pass_fds=(fd,),stdout=f,stderr=subprocess.STDOUT)
        data.update(end=stamp(),exit=result.returncode,log_sha256=hashlib.sha256(log.read_bytes()).hexdigest());store(rec,data)
        print(stamp(),name,'exit',result.returncode,flush=True)
        if result.returncode: print(log.read_text(errors='replace')[-1000:],flush=True)
        return result.returncode
def execute(names=None):
    config=read(ROOT/'stages.json');pending=[k for k in config if names is None or k in names];status={}
    start=ago()
    while pending:
        for name in pending:
            item=config[name];deps=item.get('after',[])
            if any(dep in pending for dep in deps):continue
            if not all(Path(f).exists() for f in item['ready']):continue
            status[name]=run(name,item);pending.remove(name);store(OUT/'stage-exits.json',status);start=ago();break
        else:
            if ago()-start>3600:raise TimeoutError(pending)
            time.sleep(3)
    return any(status.values())
if __name__=='__main__':sys.exit(execute(sys.argv[1:] or None))

def resolved():
    """Require the initial queue to finish, then honor independently retained operational retries."""
    initial=read(OUT/'stage-exits.json')
    if set(initial)!=set(read(ROOT/'stages.json')):
        raise ValueError('Initial stage queue has not finished')
    info={}
    for stage,code in initial.items():
        records=sorted([p for p in OUT.glob(stage+'-*.json') if p.stem.rsplit('-',1)[1].isdigit()],
                       key=lambda p:int(p.stem.rsplit('-',1)[1]))
        last=read(records[-1])
        if 'exit' not in last:raise ValueError('Still running '+stage)
        info[stage]=dict(initial_exit=code,accepted_receipt=records[-1].name,exit=last['exit'])
    return info
