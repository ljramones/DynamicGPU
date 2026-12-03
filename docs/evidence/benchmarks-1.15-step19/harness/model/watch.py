"""Postprocess the full model campaigns once their GPU jobs finish; never run hardware from this monitor."""
from datetime import datetime,timezone
from pathlib import Path
import json,subprocess,sys,time
from model import ROOT, dump, now
from review import SCOPES

root=ROOT/'results'
seen=set()
while True:
    have=[]
    for s in (*SCOPES,'control4-repeat'):
        f=root/s/'summary.json'
        if not f.exists():continue
        x=json.loads(f.read_text());have.append(s)
        if s not in seen:
            print(now(),s,x['timing'],flush=True);seen.add(s)
    if all(s in have for s in SCOPES):break
    time.sleep(15)
started=now()
p=subprocess.run([sys.executable,'-B',str(ROOT/'finalize.py')],text=True,capture_output=True)
q=ROOT/'finalization-log.txt';q.write_text(p.stdout+p.stderr)
dump(ROOT/'model-completion.json',dict(started=started,finished=now(),exit=p.returncode,scopes=have,log=str(q)))
raise SystemExit(p.returncode)
