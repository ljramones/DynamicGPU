"""Run the named Step 21 experiments under the shared DynamisGPU benchmark lock."""
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / 'queue'
OUT = ROOT / 'results/execution'
K = Path('/private/tmp/step21-kernels')
S = Path('/private/tmp/step21-short')
L = Path('/private/tmp/step21-long')
D = ROOT / 'dispatch'
SCRIPTS = {'short': S/'run.py', 'long': L/'run.py', 'long-confirm': L/'confirm.py',
           'probe': K/'probe.py', 'qualify': K/'qualify.py', 'audit': D/'run.py',
           'kernel-screen': K/'screen.py', 'build-group': K/'build_group.py'}
PACKAGES = K/'packages'
def stamp():
    return datetime.now(timezone.utc).isoformat()
def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def read(path):
    return json.loads(path.read_text())
def write(path, data):
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)
def command(job):
    cmd=SCRIPTS[job['task']]
    args=job['args']
    for arg in args:
        if not re.fullmatch(r'[\w./-]+',arg) or '..' in arg:
            raise ValueError(arg)
        if arg.startswith('/') and not Path(arg).resolve().is_relative_to(PACKAGES):
            raise ValueError(arg)
    return [sys.executable,'-B',str(cmd),*args]
def run(ticket, lock):
    job=read(ticket)
    cmd=command(job)
    name=ticket.stem
    log=OUT/(name+'.log')
    rec=OUT/(name+'.json')
    lockfile=Path(lock.name)
    fd=lock.fileno()
    env=dict(os.environ,DYNAMISGPU_BENCHMARK_LOCK_FD=str(fd),PYTHONDONTWRITEBYTECODE='1')
    info=dict(stage=name,command=cmd,script_sha256=sha(cmd[2]),start=stamp(),ticket_sha256=sha(ticket),shared_lock=str(lockfile))
    write(rec,info)
    print(stamp(),name,'starting',flush=True)
    with log.open('xb') as f:
        p=subprocess.run(cmd,env=env,pass_fds=(fd,),stdout=f,stderr=subprocess.STDOUT)
    info.update(end=stamp(),exit=p.returncode,log_sha256=sha(log))
    write(rec,info)
    print(stamp(),name,'exit',p.returncode,flush=True)
def serve(lock):
    while True:
        for q in sorted(QUEUE.glob('*.json')):
            if (OUT/(q.stem+'.json')).exists():
                continue
            payload=read(q)
            if all(Path(p).is_file() for p in payload['ready']):
                run(q,lock)
                break
        else:
            if (QUEUE/'complete').exists():
                return
            time.sleep(2)
def main():
    lockfile=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    with lockfile.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        record=dict(acquired=stamp(),shared_lock=str(lockfile),device=lockfile.stat().st_dev,
                    inode=lockfile.stat().st_ino,pid=os.getpid(),fd=lock.fileno())
        write(ROOT/'results/campaign-lock.json',record)
        try:
            serve(lock)
        finally:
            record['released']=stamp()
            write(ROOT/'results/campaign-lock.json',record)
if __name__=='__main__':
    main()
