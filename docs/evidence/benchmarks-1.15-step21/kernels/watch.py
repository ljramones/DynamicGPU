"""Refresh the compact evidence when new independently sealed package, probe or qualification completes."""
from pathlib import Path
import time,subprocess,sys,json,datetime
from build import ROOT
from verify import packet
last=None
for i in range(24*120):
    refs=[*sorted((ROOT/'results').glob('*/summary.json')),*sorted((ROOT/'qualification').glob('*/verified.json')),*sorted((ROOT/'packages').glob('*/ready.json'))]
    sig=tuple((str(p),p.stat().st_mtime_ns) for p in refs)
    if sig!=last:
        subprocess.run([sys.executable,'-B',ROOT/'verify_packages.py'],check=True)
        packet();last=sig
    finish=Path('/private/tmp/step21/results')
    selection=finish/'timing-decision.json'
    if selection.is_file():
        result=json.loads(selection.read_text())
        chosen=ROOT/'qualification'/result['package']/'verified.json'
        if chosen.is_file():
            print('Selected package and kernel evidence ready:',result['package'],flush=True)
            break
    time.sleep(30)
