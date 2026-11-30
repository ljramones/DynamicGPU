"""Predeclared independent release decisions. All hardware commands are executed by the one lock owner."""
from pathlib import Path
import sys,time
from campaign import ROOT,QUEUE,OUT,K,S,L,PACKAGES,command,write,read,SCRIPTS
def wait(p):
    while not p.is_file():time.sleep(2)
def output(p):
    wait(p)
    return read(p)
def queue(name,task,args,ready):
    item=dict(task=task,args=[str(a) for a in args],ready=[str(v) for v in [SCRIPTS[task],*ready]])
    command(item)
    f=QUEUE/(name+'.json')
    if f.exists(): assert read(f)==item
    else:write(f,item)
def complete(name):
    p=OUT/(name+'.json')
    wait(p)
    while 'exit' not in read(p):time.sleep(2)
    r=read(p)
    if r['exit']:
        # A diagnosed operational failure can have separate, preserved retry receipts.
        q=ROOT/'results/recovered'/(name+'.json')
        fix=output(q)
        rep=read(OUT/(fix['accepted_stage']+'.json'))
        assert rep['exit']==0 and rep['end'] and fix['cause']
def audit(name,fixture,pkg,arms,policy):
    queue(name,'audit',[fixture,pkg,arms,policy],[PACKAGES/pkg/'ready.json',ROOT/'dispatch/build.json'])
    complete(name)
def summary(stage,p):
    complete(stage)
    return output(p)
def group(mixed_package=None):
    queue('025-build-head2','build-group',[],[K/'group-ready.json'])
    complete('025-build-head2')
    queue('026-probe-head2','probe',['group4'],[PACKAGES/'bench2/ready.json'])
    complete('026-probe-head2')
    if mixed_package is None:
        queue('027-model-head2','short',['group4','--package',PACKAGES/'bench2'],[S/'ready.json',PACKAGES/'bench2/ready.json'])
    else:
        queue('027-model-head2','kernel-screen',[mixed_package],[K/'group-ready.json',PACKAGES/'bench2/ready.json',S/'conditional-ready.json',ROOT/'results/execution/026-probe-head2.json'])
    decision=summary('027-model-head2',S/'results/group4/summary.json')['passed']
    audit('028-audit-head2-edge','edge4','bench2','0-4-0','base')
    return 'group4' if decision else None
def package(lo,hi):
    if lo=='group4':return 'twoBoth' if hi else 'two4'
    if lo=='exact4':return 'both' if hi else 'only4'
    return 'only32' if hi else 'stock'
def confirm(lo,hi,record):
    pkg=package(lo,hi);folder=PACKAGES/pkg
    a=b=False
    if lo:
        stage='065-mixed-'+pkg
        queue(stage,'short',['mixed','--package',folder],[folder/'ready.json',S/'ready.json'])
        out=summary(stage,S/'results'/('mixed-'+pkg)/'summary.json')
        a=out['passed']
        record.append(dict(stage=stage,package=pkg,scope='short4',accepted=a))
    if hi:
        accepts=[]
        for scope in ['legacy32','independent32']:
            stage='068-confirm-'+pkg+'-'+scope
            queue(stage,'long-confirm',[scope,'--package',folder],[folder/'ready.json',L/'ready.json'])
            out=summary(stage,L/'confirmations'/scope/'summary.json')
            accepts.append(out['accepted'])
            record.append(dict(stage=stage,package=pkg,scope=scope,accepted=accepts[-1]))
        b=all(accepts)
    return lo if a else None,b
def main():
    wait(ROOT/'results/campaign-lock.json')
    wait(QUEUE/'040-long-independent.json')
    # Also audit restoration to stock in each scratch JVM after the candidate trajectory.
    for name,f,p in [('021-audit4-edge','edge4','0-1-0'),('022-audit4-normal','short4','0-1-0'),('035-audit32-original','legacy32','0-2-0'),('045-audit32-independent','independent32','0-2-0')]:
        queue(name,'audit',[f,'bench',p,'base'],[ROOT/'dispatch/build.json',PACKAGES/'bench/ready.json'])
    short=summary('010-4k-exact',S/'results/exact4/summary.json')['passed']
    complete('020-4k-probe');complete('021-audit4-edge');complete('022-audit4-normal')
    lo='exact4' if short else group()
    hi=all([summary('030-long-original',L/'results/legacy32/summary.json')['model_admission'],
            summary('040-long-independent',L/'results/independent32/summary.json')['model_admission']])
    complete('035-audit32-original');complete('045-audit32-independent')
    init=dict(short4=lo,long32=hi);record=[]
    while lo or hi:
        old=(lo,hi);lo,hi=confirm(lo,hi,record)
        if old==(lo,hi):break
        if old[0]=='exact4' and not lo:
            lo=group(package(*old))
        write(ROOT/'results/confirmation-progress.json',dict(initial=init,results=record))
    pkg=package(lo,hi);policy=('-'.join([v for v in (lo,'late32' if hi else None) if v]) or 'base')
    selected=dict(short4=lo,long32=hi,package=pkg,policy=policy,initial=init,confirmations=record)
    write(ROOT/'results/timing-decision.json',selected)
    stage='080-conformance-'+pkg
    queue(stage,'qualify',['--package',PACKAGES/pkg],[PACKAGES/pkg/'ready.json'])
    complete(stage)
    for i,(fixture,arm) in enumerate([('edge4','clean'),('short4','clean'),('legacy32','clean'),('independent32','clean')]):
        audit(str(90+i).zfill(3)+'-final-'+fixture,fixture,pkg,arm,policy)
    write(ROOT/'results/selection.json',selected)
    (QUEUE/'complete').touch()
    print('Final local selection:',selected,flush=True)
if __name__=='__main__':main()
