"""Serialize one named Step 19 experiment with the shared DynamisGPU hardware lock."""
from pathlib import Path
from datetime import datetime,timezone
import fcntl,json,os,sys,subprocess,tempfile
root=Path(__file__).resolve().parents[1]
name=sys.argv[1]
conf=json.loads((root/'stages.json').read_text())
cmd=conf[name]
lockfile=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
def now():return datetime.now(timezone.utc).isoformat()
with lockfile.open('a+') as lock:
    print(now(),name,'waiting for hardware lock',flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX)
    fd=lock.fileno();os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']=str(fd)
    logdir=root/'results'/'execution';logdir.mkdir(exist_ok=True)
    n=1
    while (logdir/f'{name}-{n}.json').exists():n+=1
    meta=logdir/f'{name}-{n}.json';log=logdir/f'{name}-{n}.log'
    receipt={'stage':name,'command':cmd,'started':now(),'status':'running','lock':str(lockfile)}
    meta.write_text(json.dumps(receipt,indent=2));print(now(),name,'running',flush=True)
    with log.open('w') as stream:
        p=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(fd,))
    receipt.update(status='complete',finished=now(),exit=p.returncode);meta.write_text(json.dumps(receipt,indent=2))
    print(now(),name,'exit',p.returncode,flush=True)
    if p.returncode:print(log.read_text()[-1800:])
    sys.exit(p.returncode)
