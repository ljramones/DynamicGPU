"""Version the initial launcher after its final receipt, then expose the conditional solo argument."""
import hashlib,json
from pathlib import Path
r=Path(__file__).resolve().parent.parent;stage=Path('/private/tmp/step24/stages')
for n in ('013-serving-boundary','014-serving-junit','021-serving-arrivals','022-serving-repeat','023-serving-legacy'):
 rec=json.loads((stage/(n+'.json')).read_text());assert 'end_utc' in rec,n
assert json.loads((r/'hybrid/decision.json').read_text())['execute']
p=r/'run.py'
s=p.read_text();saved=r/'hybrid/run-initial.py'
assert not saved.exists() and hashlib.sha256(s.encode()).hexdigest()==json.loads((r/'frozen.json').read_text())['files'][str(p)]
saved.write_text(s)
mark='mode=sys.argv[1];';assert mark in s
s=s.replace(mark,"if sys.argv[1]=='solo':\n import runpy\n runpy.run_path(str(R/'hybrid/run_hybrid.py'),run_name='__main__');sys.exit(0)\n"+mark)
p.write_text(s)
(r/'hybrid/launcher-switch.json').write_text(json.dumps({'original_sha256':hashlib.sha256(saved.read_bytes()).hexdigest(),'next_sha256':hashlib.sha256(p.read_bytes()).hexdigest()},indent=2)+'\n')
