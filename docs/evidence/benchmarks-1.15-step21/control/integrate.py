"""Fast-forward only the named local qualification branch once the verified Step 21 packet is complete."""
from pathlib import Path
import hashlib,json,subprocess,time
root=Path('/private/tmp/step21')
repo=Path('/Users/larrymitchell/Dynamis/Layer2-Geometry-Animation/DynamisGPU')
handoff=Path('/private/tmp/step21-handoff')
marker=root/'integrate-ready.json'
receipt=root/'integrated.json'
expected_base='69c0a61ded533ebe3d80fb4ecbe96d25d00846c4'
def git(directory,*args):
    return subprocess.check_output(['git','-C',str(directory),*args],text=True).strip()
while not marker.is_file(): time.sleep(4)
packet=json.loads(marker.read_text())
assert git(repo,'branch','--show-current')=='perf/1.15'
assert git(repo,'rev-parse','HEAD')==expected_base
assert not git(repo,'diff','--name-only') and not git(repo,'diff','--cached','--name-only')
tip=git(handoff,'rev-parse','refs/heads/perf/1.15')
assert tip==packet['head'] and len(tip)==40
git(handoff,'merge-base','--is-ancestor',expected_base,tip)
report='docs/benchmarks-1.15-step21.md'
data=subprocess.check_output(['git','-C',str(handoff),'show',tip+':'+report])
assert hashlib.sha256(data).hexdigest()==packet['report_sha256']
assert (root/'results/selection.json').is_file() and (root/'results/campaign-lock.json').is_file()
assert 'released' in json.loads((root/'results/campaign-lock.json').read_text())
changed=git(handoff,'diff','--name-only',expected_base,tip).splitlines()
assert report in changed and all(p in {'AGENTS.md','docs/primitives.md',report} or p.startswith(('docs/evidence/benchmarks-1.15-step21/','dynamis-gpu-primitives/src/')) for p in changed)
git(repo,'fetch','--no-tags',str(handoff),tip)
git(repo,'merge','--ff-only',tip)
assert git(repo,'rev-parse','HEAD')==tip
receipt.write_text(json.dumps({'branch':'perf/1.15','integrated':tip,'previous':expected_base},indent=2)+'\n')
print('Integrated',tip,'on local perf/1.15',flush=True)
