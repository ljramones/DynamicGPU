import csv, hashlib,json,os
from pathlib import Path
import statistics as st,subprocess,sys,tempfile

R=Path(__file__).resolve().parent; parent=R.parent; fix=Path('/private/tmp/step23-fixture/fixture')
MODEL=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']);assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    for scope in ('primary','confirm'):
        s=read(parent/(scope+'.json'));assert s['timing_gate'] and s['quality_gate']
    ready=read(R/'ready.json')
    for p,h in ready['inputs'].items():assert sha(Path(p))==h
    previous=read(parent/'ready.json')
    for p,h in previous['sources'].items():
        src=Path(p)
        if src==parent/'run.py':src=parent/'sealed'/'run.py'
        assert sha(src)==h,p
    for p,h in read(Path('/private/tmp/step22-four/ready.json'))['inputs'].items():assert sha(Path(p))==h,p
    assert sha(fix/'fixture.json')==previous['fixtures']['confirm']
    for nm,h in read(fix/'fixture.json')['ledger_hashes'].items():assert sha(fix/nm)==h
    out=R/'results';out.mkdir(exist_ok=True);d=out/f'attempt-{1+len(list(out.glob("attempt-*")))}';d.mkdir()
    cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx8g','-cp',os.pathsep.join([str(R/'classes'),*ready['cp']]),'org.dynamisengine.nn.inference.llama31metal.StaggerQuestions',str(MODEL),str(fix),'/private/tmp/step22-shared/cascade.metal',str(d),'stagger']
    save(d/'command.json',cmd)
    with (d/'java.log').open('w') as log:proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,))
    if proc.returncode:raise RuntimeError((d/'java.log').read_text()[-2800:])
    ref=read(Path(read(parent/'confirm.json')['stage_attempt'])/'logit-hashes.json')
    hashes={n:sha(d/n) for n in ref}
    matches=sum(ref[n]==v for n,v in hashes.items());save(d/'logit-hashes.json',hashes)
    assert matches==len(ref)==289
    rr=[x for x in rows(d/'arrivals.csv') if int(x['pair'])>=0];assert len(rr)==12
    result={}
    for arm in ('stock','candidate'):
        a=[r for r in rr if r['route']==arm]; assert len(a)==6
        tt=[int(x['hot_ttft_ns'])/1e6 for x in a]
        result[arm]=dict(user_median_ttft_ms=[st.median(v-50*u for v in tt) for u in range(4)],whole_ms=st.mean(int(x['batch_total_ns']) for x in a)/1e6,wait_for_last_arrival_ms=(150 if arm=='candidate' else 0))
    wins=lambda key:sum(int(next(x for x in rr if int(x['pair'])==i and x['route']=='stock')[key])>int(next(x for x in rr if int(x['pair'])==i and x['route']=='candidate')[key]) for i in range(6))
    out=dict(attempt=str(d),timing=result,arrival_offsets_ms=[0,50,100,150],ttft_wins=wins('hot_ttft_ns'),response_wins=wins('batch_total_ns'),frozen_matches=matches)
    save(R/'summary.json',out);save(d/'summary.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
