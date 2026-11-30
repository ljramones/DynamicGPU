"""Register successor measurements only after their prerequisite completes successfully."""
import json
import time
from campaign import ROOT, submit

def ready(ticket):
    f=ROOT/'stages'/(ticket+'.json')
    while True:
        if f.exists():
            rec=json.loads(f.read_text())
            if 'exit' in rec:return rec['exit']==0
        time.sleep(.2)
if __name__=='__main__':
    import sys
    previous=sys.argv[1]
    stages=[('016-retry-calibrate','calibrate-mps'),('017-retry-cpu','java-cpu'),('018-retry-mps','java-mps'),('019-retry-score','score'),('025-retry-timing','timing')]
    for name,kind in stages[int(sys.argv[2]) if len(sys.argv)>2 else 0:]:
        if not ready(previous):
            print('Prerequisite unsuccessful:',previous,flush=True);raise SystemExit(1)
        submit(name,'port',[kind]);previous=name
        print('Registered',name,flush=True)
