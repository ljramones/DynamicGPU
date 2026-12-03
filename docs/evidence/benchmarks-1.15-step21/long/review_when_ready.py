"""Refresh the independent verification packet after new completed prompt confirmations."""
import sys,time
from common import *
from verify import do
def ready():
    prim=[ROOT/'results'/s/'summary.json' for s in SCOPES]
    if any(not p.exists() for p in prim):return None
    return [sha(p) for p in prim]+[sha(p) for s in SCOPES for p in sorted((ROOT/'confirmations'/s).glob('attempt-*/complete.json'))]
if __name__=='__main__':
    until=time.monotonic()+6*3600
    previous=None
    while time.monotonic()<until:
        current=ready()
        if current and current!=previous:
            do();previous=current
            result=[read(ROOT/'results'/s/'summary.json')['model_admission'] for s in SCOPES]
            note('rechecked packet',read(ROOT/'packet.json'))
            if not all(result):break
            if all((ROOT/'confirmations'/s/'summary.json').exists() for s in SCOPES):break
        time.sleep(10)
