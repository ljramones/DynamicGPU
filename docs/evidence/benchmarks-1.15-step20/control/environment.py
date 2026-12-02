from pathlib import Path
import json,subprocess
from datetime import datetime,timezone
r=Path(__file__).resolve().parents[1]
def get(cmd):
    p=subprocess.run(cmd,capture_output=True,text=True)
    return dict(exit=p.returncode,stdout=p.stdout.strip(),stderr=p.stderr.strip())
def rev(p):
    return get(['git','-C',str(p),'rev-parse','HEAD'])
prior=json.loads(Path('/private/tmp/step19/results/environment.json').read_text())
env=dict(observed=datetime.now(timezone.utc).isoformat(),os=get(['sw_vers']),arch=get(['uname','-m']),power=get(['pmset','-g','custom']),jdk=get(['java','-version']),gpu=rev('/private/tmp/step20-handoff'),previous_hardware=prior['prior_hardware'],native=prior['native_reference'])
(r/'results/environment.json').write_text(json.dumps(env,indent=2)+'\n')
