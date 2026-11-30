"""Automatically verify a warranted guarded package once the parent completes its three locked runs."""
import json,subprocess,sys,time
from pathlib import Path
p=Path(__file__).resolve().parents[1]
while not (p/'decisions.json').is_file():time.sleep(15)
if not json.loads((p/'decisions.json').read_text())['model_gates']['exact']['all_model_gates']:raise SystemExit(0)
out=p/'rc-results'
while not all((out/s/'summary.json').is_file() for s in ('legacy32','independent32','control4')):time.sleep(15)
check=subprocess.run([sys.executable,'-B',str(p/'rc-controller/verify_rc.py')],capture_output=True,text=True)
(out/'verify.log').write_text(check.stdout+check.stderr)
raise SystemExit(check.returncode)
