"""Run sealed second confirmation against original stock and remeasure all legacy gates.

Call after freezing a follow-up policy. Source identity and the inherited hardware lock are mandatory.
Each checkout receives output under its own phase name. Stock reserve is written to the same
baseline directory as original calibration, prior stock holdout and supplementary calibration.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--sha',required=True)
p.add_argument('--out',type=Path,required=True)
args=p.parse_args()
fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']);os.fstat(fd)
base=Path('/private/tmp/dynamisgpu-step13-selector-reference')
baseline=Path('/private/tmp/step13-20261128/selector/runs')
target='docs/evidence/benchmarks-1.15-step13-selectors/run.py'
jobs=[(base,'stockreserve','5025e5b',baseline)]
for phase in ('reserve','regression','holdout','recheck','reextra'):
    jobs.append((args.candidate,phase,args.sha,args.out))
for tree,phase,pin,output in jobs:
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=tree,text=True).strip()
    if not sha.startswith(pin):raise ValueError(f'{phase}: expected {pin}; observed {sha}')
    command=[sys.executable,'-B',target,phase,'--out',str(output)]
    start=dt.datetime.now(dt.timezone.utc).isoformat()
    print(start,'start',phase,flush=True)
    rc=subprocess.run(command,cwd=tree,pass_fds=(fd,)).returncode
    end=dt.datetime.now(dt.timezone.utc).isoformat()
    with (baseline.parent/'queue.jsonl').open('a') as f:
        print(json.dumps(dict(phase=phase,start=start,end=end,cwd=str(tree),argv=command,source=sha,exit=rc)),file=f)
    print(end,'end',phase,'exit',rc,flush=True)
    if rc:raise SystemExit(rc)
