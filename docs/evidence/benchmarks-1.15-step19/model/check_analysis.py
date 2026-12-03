"""CPU-only regression checks of the timing and numerical decision rules; no model benchmark data is generated."""
import csv,math,sys,tempfile
from pathlib import Path
from model import schedule,write
from results import summarize

def smoke(scope):
    resident=scope=='resident32';n=4096 if scope=='control4' else 32768
    arms=['stock','exact','wide']+([] if resident else ['native'])
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);times=[];tokens=[];hashes=[];pref=[];agreement=[]
        for fork in (1,2):
            for k in (['model'] if resident else arms):pref.append(dict(fork=fork,arm=k,prefix_ns=1))
            for block,order in enumerate(schedule(resident,fork),1):
                for slot,a in enumerate(order,1):
                    # wide loses two of eight packaged blocks, while remaining faster on average.
                    t={'stock':20,'exact':19,'wide':21 if block==1 else 18,'native':16}[a]
                    times.append(dict(arm=a,fork=fork,block=block,slot=slot,prior=order[slot-2] if slot>1 else '',total_ns=int(t*128e6),first_ms=t,early_ms=t,late_ms=t))
                    tokens.extend(dict(arm=a,fork=fork,block=block,position=pos,wall_ns=t*10**6) for pos in range(n,n+128))
            for pos in range(n-1,n+128):
                for a in arms:hashes.append(dict(arm=a,position=pos,fork=fork,expected_match=True,replicate_match=True,sha256='same',stock_sha256='same'))
                for r,a in [('native','stock'),('native','exact'),('native','wide'),('stock','wide')]:
                    agreement.append(dict(position=pos,reference=r,candidate=a,fork=fork,next_input_id=1 if pos<n+127 else '',delta_next_nll=0 if pos<n+127 else '',
                            ref_top1_margin=.02 if pos==n else .2,verdict='PASS',top1_agrees=1,kl_ref_candidate_nats=0,rms_logits=0,max_abs_logits=0))
        for f,v in [('trajectories',times),('tokens',tokens),('hashes',hashes),('prefix',pref),('agreement',agreement)]:write(root/(f+'.csv'),v)
        summary=summarize(root,scope)
        assert summary['close_margins_le_0_1']==[n]
        assert summary['numerics']['exact']['candidate_numerical_gate']
        if not resident and n!=4096:
            assert summary['timing']['exact']['speed_gate']
            assert not summary['timing']['wide']['speed_gate'] and summary['timing']['wide']['mean_saved_ms']>0
        print(scope, 'passed')
if __name__=='__main__':
    for name in ('legacy32','independent32','resident32','control4'):smoke(name)
