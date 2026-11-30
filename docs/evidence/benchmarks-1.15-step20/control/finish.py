"""Audit the selected subset and, when warranted by the independent native measurement, screen page addressing."""
from pathlib import Path
import subprocess,sys,time
from serial import ROOT,read,store,run
def wait(p,minutes):
    start=time.monotonic()
    while not p.is_file():
        if time.monotonic()-start>minutes*60:raise TimeoutError(p)
        time.sleep(4)
r=ROOT/'results';wait(r/'selection.json',240)
subprocess.run([sys.executable,'-B',ROOT/'control/final_routes.py'],check=True)
s=read(r/'selection.json');m=Path('/private/tmp/step20-model/results')
share=read(m/'independent32/summary.json')['windows']['response']['native_share']
if s['adopt32'] and .86<=share<.90:
    page=Path('/private/tmp/step20-page')
    wait(page/'ready.json',15)
    ex=run('constant-page-index',{'command':['python3','-B',str(page/'screen.py')],'ready':[str(page/'ready.json')]})
    result=dict(screened=True,exit=ex,native_share=share)
else:
    result=dict(screened=False,exit=0,adopt32=s['adopt32'],native_share=share,reason='The 32K promotion and near-target condition did not both hold.')
store(r/'optional-index.json',result)
sys.exit(result['exit'])
