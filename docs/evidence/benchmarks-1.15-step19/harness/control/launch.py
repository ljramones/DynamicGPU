"""Run each fixed Step 19 stage with independent lock receipts, preserving all attempts."""
from pathlib import Path
from datetime import datetime,timezone
import sys,subprocess,os,json,time
r=Path(__file__).resolve().parents[1]; model=Path('/private/tmp/step19-model'); fixture=Path('/private/tmp/step19-fixture');kern=Path('/private/tmp/step19-kernels/v2')
def stamp():return datetime.now(timezone.utc).isoformat()
def waitfor(path,timeout=3600):
 start=time.monotonic()
 while not path.is_file():
  if time.monotonic()-start>timeout:raise RuntimeError('Readiness timeout: '+str(path))
  time.sleep(3)
def stage(name):
 p=subprocess.run([sys.executable,'-B',r/'control/run.py',name])
 print(stamp(),name,'exit',p.returncode,flush=True)
 return p.returncode
waitfor(fixture/'native-summary.json')
results={}
for name in ['trace-stock-4096','isolated','legacy32','independent32','control4','resident32','trace-exact-32768','trace-wide-32768']:
 if name=='isolated':
  waitfor(kern/'provenance.json');waitfor(model/'step19-ready.json')
 results[name]=stage(name)
(r/'results/master-exits.json').write_text(json.dumps(results,indent=2));sys.exit(any(results.values()))
