"""Install two validated local Step 24 git references, leaving the user's checkout of NNJava in place."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT=Path('/private/tmp/step24')
GPU=Path('/Users/larrymitchell/Dynamis/Layer2-Geometry-Animation/DynamisGPU')
NN=Path('/Users/larrymitchell/Dynamis/AI-extra/NeuralNetworks')
GPU_SRC=Path('/private/tmp/step24-handoff')
NN_SRC=Path('/private/tmp/step24-nnjava')
BASE='b0cec7f1b48af1b43676cc379b581b414f0c9750'
NN_BASE='2438b75a49ac6c545187199f0326e038a8f01665'
DOC='docs/benchmarks-1.15-step24.md'
EVID='docs/evidence/benchmarks-1.15-step24/'
def git(w,*args):
    return subprocess.check_output(['git','-C',str(w),*args],text=True).strip()
def main():
    flag=ROOT/'ready-to-install.json'
    while not flag.is_file(): time.sleep(3)
    info=json.loads(flag.read_text()); rev=info['gpu']; nn=info['nnjava']
    assert git(GPU_SRC,'rev-parse','HEAD')==rev and git(GPU_SRC,'rev-parse',rev+'^')==BASE
    assert git(NN_SRC,'rev-parse','perf/step24')==nn
    subprocess.run(['git','-C',NN_SRC,'merge-base','--is-ancestor',NN_BASE,nn],check=True)
    a=git(NN_SRC,'diff','--name-only',NN_BASE,nn).splitlines()
    assert a and all(n.startswith(('nnjava-gguf-metal/','tools/research/loom/')) for n in a),a
    b=git(GPU_SRC,'diff','--name-only',BASE,rev).splitlines()
    assert DOC in b and all(n in ('AGENTS.md',DOC) or n.startswith(EVID) for n in b)
    assert hashlib.sha256((GPU_SRC/DOC).read_bytes()).hexdigest()==info['doc_sha256']
    assert git(GPU,'branch','--show-current')=='perf/1.15' and git(GPU,'rev-parse','HEAD')==BASE
    assert not git(GPU,'diff','--name-only','--','AGENTS.md',DOC,EVID[:-1])
    assert git(NN,'branch','--show-current')!='perf/step24'
    existing=git(NN,'branch','--list','perf/step24')
    if existing: assert git(NN,'rev-parse','perf/step24')==nn
    git(NN,'fetch','--no-tags',str(NN_SRC),'refs/heads/perf/step24:refs/heads/perf/step24')
    git(GPU,'fetch','--no-tags',str(GPU_SRC),rev)
    git(GPU,'merge','--ff-only',rev)
    assert git(NN,'rev-parse','perf/step24')==nn and git(GPU,'rev-parse','HEAD')==rev
    (ROOT/'installed.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Installed verified local Step 24 code and evidence',info,flush=True)
if __name__=='__main__':main()
