"""Post-gate command routing. Original scientific worker is stored at sealed/run.py."""
from pathlib import Path
import hashlib,json,os,subprocess,sys
R=Path(__file__).resolve().parent
if sys.argv[1:]==['stagger']:
    ready=json.loads((R/'stagger/ready.json').read_text())
    path=R/'stagger/run.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ready['inputs'][str(path)]
    os.execv(sys.executable,[sys.executable,'-B',str(path)])
raise SystemExit('Initial benchmark is sealed; reproduce with the archived run.py and its original ready.json at the original locations.')
