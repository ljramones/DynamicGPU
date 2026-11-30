"""Independently qualify the two ranges, then test the selected ordinary package on fresh trajectories."""
from pathlib import Path
import json,sys,time
from serial import ROOT,OUT,read,run,store,resolved
M=Path('/private/tmp/step20-model')
K=Path('/private/tmp/step20-kernels')
BASE=read(ROOT/'stages.json')
record={'confirmations':[]}
def stage(name,cmd,ready):
 item={'command':['python3','-B',*map(str,cmd)],'ready':list(map(str,ready))}
 return run(name,item)
def package(lower,upper):
 if lower and upper:return K/'package'
 return K/'subsets'/('only24' if lower else 'only32')/'package'
def confirmation(lower,upper):
 pkg=package(lower,upper)
 scopes=(['legacy32','independent32'] if upper else [])+(['seam24'] if lower else [])
 decisions={}
 for scope in scopes:
    label='confirm-'+('combined' if pkg.parent==K else pkg.parent.name)+'-'+scope
    ex=stage(label,[M/'confirm.py',scope,'--package',pkg],[M/'confirmation-seal.json'])
    if ex: raise RuntimeError('Confirmation stage failed: '+label)
    s=read(M/'confirmations'/scope/'summary.json')
    decisions[scope]=s['accepted']
    record['confirmations'].append(dict(stage=label,scope=scope,package=str(pkg),attempt=s.get('attempt'),accepted=s['accepted'],summary=s))
    store(ROOT/'results/selection-progress.json',record)
 return lower and decisions.get('seam24',False),upper and all(decisions.get(s,False) for s in ('legacy32','independent32'))
while True:
 if (OUT/'stage-exits.json').exists():
    exits=read(OUT/'stage-exits.json')
    if set(exits)==set(BASE):break
 time.sleep(6)
verified=resolved()
store(ROOT/'results/resolved-stages.json',verified)
if any(x['exit'] for x in verified.values()):raise SystemExit('An operational failure still requires recovery')
g={s:read(M/'results'/s/'summary.json')['model_admission'] for s in ['legacy32','independent32','seam24']}
record['initial']=g
lo=g['seam24'];hi=g['legacy32'] and g['independent32']
if lo or hi:
 l2,h2=confirmation(lo,hi)
 if (lo,hi)!=(l2,h2) and (l2 or h2):
    # The successful independent range now has a different production binary. Confirm that binary.
    l2,h2=confirmation(l2,h2)
 lo,hi=l2,h2
if lo or hi:
 pkg=package(lo,hi);q=K/'qualification/exact/profile-exits.json'
 if pkg.parent!=K:
    ex=stage('conformance-'+pkg.parent.name,[pkg.parent/'qualify.py'],[pkg/'ready.json'])
    if ex: raise RuntimeError('Subset qualification failed')
    q=pkg.parent/'qualification/exact/profile-exits.json'
 sig=read(q);assert set(sig)=={'portable','metal','moltenvk','lavapipe','cross'} and not any(sig.values()),sig
 record.update(selected_package=str(pkg),source=read(pkg/'provenance.json'),qualified_profiles=str(q))
record.update(adopt24=lo,adopt32=hi)
store(ROOT/'results/selection.json',record)
print('Decision',lo,hi,flush=True)
