"""Generate ordinary and final reviewer packets as the serialized hardware controller finishes."""
import sys,time,subprocess
from pathlib import Path
import json
from datetime import datetime,timezone
root=Path(__file__).resolve().parent
scopes=('legacy32','independent32','seam24')
def wait(pred):
    while not pred():time.sleep(8)
def call(stage):
    start=datetime.now(timezone.utc).isoformat()
    log=root/(stage+'-verify.log')
    with log.open('w') as stream:ret=subprocess.run([sys.executable,'-B',root/'review.py'],stdout=stream,stderr=subprocess.STDOUT)
    (root/(stage+'-packet.json')).write_text(json.dumps(dict(start=start,finished=datetime.now(timezone.utc).isoformat(),exit=ret.returncode,log=str(log)),indent=2))
    if ret.returncode:raise SystemExit(ret.returncode)
wait(lambda: all((root/'results'/scope/'summary.json').is_file() for scope in scopes))
call('ordinary')
which=json.loads((root/'model-checks.json').read_text())['model_admitted_scopes']
if which:
    wait(lambda: all((root/'confirmations'/s/'summary.json').is_file() for s in which))
    call('final')
