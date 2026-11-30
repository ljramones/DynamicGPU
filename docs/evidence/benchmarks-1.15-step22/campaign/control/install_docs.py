"""Fast-forward only a verified, documentation-only Step 22 commit into the local checkout."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/private/tmp/step22')
FROM=Path('/private/tmp/step22-handoff')
TO=Path('/Users/larrymitchell/Dynamis/Layer2-Geometry-Animation/DynamisGPU')
DOC='docs/benchmarks-1.15-step22.md'
EVID='docs/evidence/benchmarks-1.15-step22/'
BASE='5cf94d7639110d0d9f8c629c41b9eee0b7498869'
def git(repo,*args):return subprocess.check_output(['git','-C',repo,*args],text=True).strip()
def main():
    while not (ROOT/'docs-ready.json').is_file():
        time.sleep(5)
    receipt=json.loads((ROOT/'docs-ready.json').read_text())
    rev=receipt['revision']
    assert rev==git(FROM,'rev-parse','research/step22') and git(FROM,'rev-parse',rev+'^')==BASE
    names=git(FROM,'diff','--name-only',BASE,rev).splitlines()
    assert DOC in names and all(n in ('AGENTS.md',DOC) or n.startswith(EVID) for n in names)
    assert hashlib.sha256(subprocess.check_output(['git','-C',FROM,'show',rev+':'+DOC])).hexdigest()==receipt['report_sha256']
    if git(TO,'branch','--show-current')!='perf/1.15' or git(TO,'rev-parse','HEAD')!=BASE:
        raise RuntimeError('Local branch advanced; preserved the result on the isolated documentation branch')
    assert not git(TO,'diff','--name-only','--','AGENTS.md',DOC,EVID[:-1])
    remote=git(TO,'fetch','--no-tags',str(FROM),rev)
    git(TO,'merge','--ff-only',rev)
    assert git(TO,'rev-parse','HEAD')==rev
    (ROOT/'local-install.json').write_text(json.dumps({'branch':'perf/1.15','revision':rev,'report':str(TO/DOC)})+'\n')
    print('Integrated the Step 22 report and reviewed evidence locally at',rev,flush=True)
if __name__=='__main__':main()
