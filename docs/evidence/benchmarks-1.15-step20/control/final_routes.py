"""Verify live routing once more if a narrower release binary was selected by the independent gates."""
from serial import ROOT,read,store,run
import time
decision=ROOT/'results/selection.json'
while not decision.exists():time.sleep(8)
s=read(decision);result={}
if s['adopt24']!=s['adopt32']:
 for fixture in ['legacy32','independent32','seam24']:
    cmd=['python3','-B',str(ROOT/'dispatch/run.py'),fixture,'--final']
    result[fixture]=run('final-routes-'+fixture,dict(command=cmd,ready=[str(decision)]))
store(ROOT/'results/final-routes.json',result)
if any(result.values()):raise SystemExit(1)
