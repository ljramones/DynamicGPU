"""Construct deterministic block-randomized real and sham comparisons before hardware work."""
import hashlib
import random
from common import ROOT,SCOPES,save
def schedules():
    all_schedules={}
    for s in SCOPES:
        forks={}
        for f in (1,2):
            rng=random.Random('NNJava Step 21 long design v1 '+s+' '+str(f))
            apos=[True,True,False,False];rng.shuffle(apos)
            realfirst=[True,True,False,False];rng.shuffle(realfirst)
            slots=[]
            for b,(a_first,r_first) in enumerate(zip(apos,realfirst),1):
                for j,kind in enumerate(['real','sham'] if r_first else ['sham','real'],1):
                    for i,label in enumerate(['A','B'] if a_first else ['B','A'],1):
                        ticket=hashlib.sha256(rng.randbytes(16)).hexdigest()[:12]
                        mode=2 if kind=='real' and label=='B' else 0
                        slots.append(dict(fork=f,block=b,pair_slot=j,slot=i,ticket=ticket,kind=kind,arm=label,mode=mode))
            assert len({x['ticket'] for x in slots})==16
            forks[str(f)]=slots
        all_schedules[s]=forks
    return all_schedules
if __name__=='__main__':save(ROOT/'schedule.json',schedules())
