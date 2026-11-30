"""Compile the resident test client without GPU access and seal the inputs before the first trajectory."""
import subprocess
import sys
from common import *
from schedule import schedules
from analysis import analyze
def prepare():
    cp=package(KERNEL)
    assert read(ROOT/'schedule.json')==schedules()
    for s in SCOPES:
        for f in ('1','2'):
            r=schedules()[s][f]
            for k in ('real','sham'):
                p=[x for x in r if x['slot']==1 and x['kind']==k]
                assert len(p)==4 and sum(x['pair_slot']==1 for x in p)==2 and sum(x['arm']=='A' for x in p)==2
            assert sum(x['mode']==2 for x in r)==4
    (ROOT/'classes').mkdir(exist_ok=True)
    cmd=['javac','-g','--release','25','-cp',':'.join(cp['exact']),'-d',ROOT/'classes',ROOT/'Resident21.java']
    subprocess.run(cmd,check=True)
    json_sources=[FIX/'fixtures.json',KERNEL/'arms.json',KERNEL/'ready.json',KERNEL/'provenance.json',KERNEL/'artifacts.json',BASE/'arms.json']
    sources=[*ROOT.glob('*.py'),ROOT/'Resident21.java',ROOT/'protocol.md',ROOT/'schedule.json',ROOT/'classes/Resident21.class',OLD/'support/score.py',OLD/'support/step13_reference.py',THERMAL,*json_sources]
    for s in SCOPES:sources+=[FIX/(s+'.csv'),OLD/'results'/s/'hashes.csv',OLD/'results'/s/'agreement.csv',OLD/'results'/s/'summary.json']
    pins={str(p):sha(p) for p in sources}
    info=dict(created=now(),bench_jar=sha(cp['exact'][3]),stock_jar=sha(cp['stock'][3]),checkpoint=MODEL.name.removeprefix('sha256-'),command=list(map(str,cmd)),pins=pins)
    save(ROOT/'ready.json',info);print('ready',len(pins),info['bench_jar'])
if __name__=='__main__':prepare()
