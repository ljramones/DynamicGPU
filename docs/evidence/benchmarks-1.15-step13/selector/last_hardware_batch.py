"""The finite Step 13 follow-up. Measures a frozen candidate, at most one family rollback, and all five product profiles."""
import datetime as dt
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
ROOT=Path('/private/tmp/step13-20261128/selector')
SECOND=Path('/private/tmp/dynamisgpu-step13-selector-second')
ASSEMBLED=Path('/private/tmp/dynamisgpu-step13-selector-assembled')
PRODUCT=Path('/private/tmp/dynamisgpu-step13-selector-product')
PROFILES=('portable','metal','moltenvk','cross','lavapipe')
def sha(tree):
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=tree,text=True).strip()
    if subprocess.check_output(['git','status','--short','--untracked-files=no'],cwd=tree):raise RuntimeError('dirty '+str(tree))
    return actual
def ready(name,seconds):
    path=ROOT/name
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        if path.is_file():return json.loads(path.read_text())
        time.sleep(2)
    raise TimeoutError(name)
def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()
def run(cmd,cwd,env,log):
    start=stamp();print(start,'start',*cmd,flush=True,file=log)
    rc=subprocess.run(cmd,cwd=cwd,env=env,pass_fds=(int(env['DYNAMISGPU_BENCHMARK_LOCK_FD']),),stdout=log,stderr=subprocess.STDOUT).returncode
    end=stamp()
    with (ROOT/'last-job.jsonl').open('a') as ledger:
        print(json.dumps(dict(start=start,end=end,cwd=str(cwd),command=list(map(str,cmd)),exit=rc)),file=ledger)
    print(end,'exit',rc,flush=True,file=log)
    return rc
def main():
    freeze=ready('second-source.json',2)
    if sha(SECOND)!=freeze['sha']:raise ValueError('second pin')
    lockfile=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    with lockfile.open('a') as lock,(ROOT/'last-controller.log').open('a',buffering=1) as log:
        print(stamp(),'queued for',lockfile,file=log)
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        print(stamp(),'acquired',lockfile,file=log)
        opts='-Daether.syncContext.named.factory=rwlock-local'
        env=dict(os.environ,DYNAMISGPU_BENCHMARK_LOCK_FD=str(lock.fileno()),MAVEN_ARGS=os.environ.get('MAVEN_ARGS','')+' '+opts)
        cmd=[sys.executable,'-B',str(ROOT/'second_confirmation.py'),'--candidate',str(SECOND),'--sha',freeze['sha'],'--out',str(ROOT/'runs-second')]
        rc=run(cmd,SECOND,env,log)
        if rc:return rc
        # A fresh CPU process scores the completed grids and commits only eligible families.
        # Waiting is bounded and can request at most one measured assembled variant.
        record=ready('assembled-ready.json',1200)
        if record['assemble']:
            if sha(ASSEMBLED)!=record['benchmark_sha']:raise ValueError('assembled pin')
            for phase in ('regression','reserve','holdout','recheck','reextra'):
                cmd=[sys.executable,'-B','docs/evidence/benchmarks-1.15-step13-selectors/run.py',phase,'--out',str(ROOT/'runs-assembled')]
                if run(cmd,ASSEMBLED,env,log):return 1
        if sha(PRODUCT)!=record['product_sha']:raise ValueError('product pin')
        out=Path('/private/tmp/step13-20261128/conformance/selectors')
        conf=[sys.executable,'-B',str(PRODUCT/'docs/evidence/benchmarks-1.15-step7/run.py'),'--out',str(out),'--only',*('conf-'+p for p in PROFILES)]
        if run(conf,PRODUCT,env,log):return 1
        verify=[sys.executable,'-B',str(ROOT/'verify_conformance.py'),str(out),str(ROOT/'conformance-receipts'),'--revision',record['product_sha']]
        return run(verify,PRODUCT,env,log)
if __name__=='__main__':raise SystemExit(main())
