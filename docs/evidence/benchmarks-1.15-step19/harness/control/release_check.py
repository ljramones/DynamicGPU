"""Recompute allmodel gates after the prospective 4K repeat and qualify the exact final source only if v2 qualifies."""
import json,subprocess,sys,time
from pathlib import Path
r=Path(__file__).resolve().parents[1]
m=Path('/private/tmp/step19-model')
def read(p):return json.loads(p.read_text())
def call(*args):return subprocess.run([sys.executable,'-B',*map(str,args)]).returncode
while not (r/'results/followup-exits.json').is_file():time.sleep(10)
allscopes=['control4','legacy32','resident32','independent32']
if not all((m/'results'/s/'summary.json').is_file() for s in allscopes):
 raise SystemExit('Incomplete model stage. Recover failed stages before applying final gates.')
if (m/'results/control4-repeat/summary.json').is_file() or not (m/'decisions.json').is_file():
 if call(m/'finalize.py'):raise SystemExit('Final model verification failed')
g=read(m/'decisions.json')['model_gates']['exact']
results={'v2_model_qualified':g['all_model_gates']}
if g['all_model_gates']:
 for s in ['rc-legacy32','rc-independent32','rc-control4','qualification-exact-rc']:
  results[s]=call(r/'control/run.py',s)
 results['verification']=call(m/'rc-controller/verify_rc.py')
(r/'results/release-check.json').write_text(json.dumps(results,indent=2)+'\n')
print(results,flush=True)
