"""Record the new benchmark report and evidence on the isolated documentation branch."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from deliver import DEST, ROOT
from check_delivery import main as verify_delivery

BASE='5cf94d7639110d0d9f8c629c41b9eee0b7498869'
REPO=Path('/private/tmp/step22-handoff')
DOC='docs/benchmarks-1.15-step22.md'
EVID='docs/evidence/benchmarks-1.15-step22'
def git(*args):return subprocess.check_output(['git','-C',REPO,*args],text=True).strip()
def main():
    verify_delivery()
    assert git('rev-parse','HEAD')==BASE and git('branch','--show-current')=='research/step22'
    review=DEST/'review';shutil.copytree(review,REPO/EVID,dirs_exist_ok=True)
    (REPO/EVID/'.gitattributes').write_text('* -text\n')
    s=(review/'benchmarks-1.15-step22.md').read_text()
    for k in ['pinned','selective-kv','shared-prefix','four-requests','campaign']:
        s=s.replace(']('+k+'/','](evidence/benchmarks-1.15-step22/'+k+'/')
    (REPO/DOC).write_text(s)
    guide=REPO/'AGENTS.md';old=guide.read_text()
    mark='- **Releases:**'
    assert old.count(mark)==1
    guide.write_text(old.replace(mark,'- For the matched Step 10–21 scoreboard, long-context selective KV reads, and real four-request shared-prefix experiment on M4 Max, see [Step 22](docs/benchmarks-1.15-step22.md).\n'+mark))
    git('add','--','AGENTS.md',DOC)
    git('add','--force','--',EVID)
    staged=git('diff','--cached','--name-only').splitlines()
    assert all(p in ('AGENTS.md',DOC) or p.startswith(EVID+'/') for p in staged)
    git('commit','-m','docs(perf): record matched decode and shared-prefix experiments')
    rev=git('rev-parse','HEAD')
    for f in (REPO/EVID).rglob('*'):
        if f.is_file():
            # Verify inclusion of every compact member, including ordinarily ignored file extensions.
            obj=subprocess.run(['git','-C',REPO,'cat-file','-e',rev+':'+f.relative_to(REPO).as_posix()])
            if obj.returncode:raise RuntimeError('Untracked component: '+str(f))
    (ROOT/'docs-ready.json').write_text(json.dumps({'base':BASE,'revision':rev,'report_sha256':hashlib.sha256((REPO/DOC).read_bytes()).hexdigest()})+'\n')
if __name__=='__main__':main()
