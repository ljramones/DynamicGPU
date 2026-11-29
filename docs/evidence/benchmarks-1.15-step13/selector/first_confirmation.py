"""Run the stock holdout and frozen candidate, then supplementary discovery, when the scheduler grants the GPU."""
import os,subprocess,sys,json,datetime as dt
from pathlib import Path
out=Path('/private/tmp/step13-20261128/selector/runs');fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']);os.fstat(fd)
base=Path('/private/tmp/dynamisgpu-step13-selector-reference')
candidate=Path('/private/tmp/dynamisgpu-step13-selector-candidate')
target='docs/evidence/benchmarks-1.15-step13-selectors/run.py'
jobs=[(base,'stockholdout','5025e5b'),(candidate,'holdout','37fcc92'),(candidate,'recheck','37fcc92'),(candidate,'regression','37fcc92'),(base,'extra','5025e5b')]
for tree,phase,frozen in jobs:
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=tree,text=True).strip()
    if not sha.startswith(frozen):raise ValueError(f'{phase}: source mismatch {sha}')
    args=[sys.executable,'-B',target,phase,'--out',str(out)]
    start=dt.datetime.now(dt.timezone.utc).isoformat();print(start,'start',phase,flush=True)
    rc=subprocess.run(args,cwd=tree,pass_fds=(fd,)).returncode
    end=dt.datetime.now(dt.timezone.utc).isoformat()
    with (out.parent/'queue.jsonl').open('a') as f:print(json.dumps(dict(phase=phase,source=sha,start=start,end=end,argv=args,cwd=str(tree),exit=rc)),file=f)
    print(end,'end',phase,'exit',rc,flush=True)
    if rc:raise SystemExit(rc)
