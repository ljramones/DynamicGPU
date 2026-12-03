"""Install the explicit post-gate stagger stage after both simultaneous runs exit."""
from pathlib import Path
import hashlib,json,shutil,sys
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(s):return hashlib.sha256(s).hexdigest()
assert all(read(R/f'{s}.json')['timing_gate'] and read(R/f'{s}.json')['quality_gate'] for s in ('primary','confirm'))
last=read(Path('/private/tmp/step23/stages/030-private-quiet.json'))
assert last['exit']==0 and Path(read(R/'primary.json')['stage_attempt']).name!='attempt-1'
current=R/'run.py';sealed=R/'sealed';sealed.mkdir(exist_ok=True)
original=sealed/'run.py'
if not original.exists():shutil.copy2(current,original);shutil.copy2(R/'ready.json',sealed/'ready.json')
h=sha(original.read_bytes());assert h==read(R/'ready.json')['sources'][str(current)]
wrapper='''"""Post-gate command routing. Original scientific worker is stored at sealed/run.py."""
from pathlib import Path
import hashlib,json,os,subprocess,sys
R=Path(__file__).resolve().parent
if sys.argv[1:]==['stagger']:
    ready=json.loads((R/'stagger/ready.json').read_text())
    path=R/'stagger/run.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ready['inputs'][str(path)]
    os.execv(sys.executable,[sys.executable,'-B',str(path)])
raise SystemExit('Initial benchmark is sealed; reproduce with the archived run.py and its original ready.json at the original locations.')
'''
tmp=R/'new-wrapper.py';tmp.write_text(wrapper);tmp.replace(current)
print(h,sha(current.read_bytes()))
