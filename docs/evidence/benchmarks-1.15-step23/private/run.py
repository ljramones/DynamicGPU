"""Run one frozen model process and check all complete first/continuation outputs."""
import array, csv, hashlib, json, math, os
from pathlib import Path
from statistics import mean, median
import subprocess, sys, tempfile, zipfile

R=Path(__file__).resolve().parent
FOUR=Path('/private/tmp/step22-four')
ARCH=FOUR/'fact-test'
PIN=Path('/private/tmp/step22-pinned')
MODEL=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
FIXTURES={'primary':ARCH/'fixture','confirm':Path('/private/tmp/step23-fixture/fixture')}
MSL=Path('/private/tmp/step22-shared/cascade.metal')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,val):p.write_text(json.dumps(val,indent=2,allow_nan=False)+'\n')
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rr):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,rr[0].keys());w.writeheader();w.writerows(rr)
def analyze(scope,d):
    fixture=FIXTURES[scope];meta=read(fixture/'fixture.json'); users=meta['users']
    old=read(ARCH/'results/attempt-1/logit-hashes.json') if scope=='primary' else {}
    ledger={'prefix.f32':sha(d/'prefix.f32')};oldmatch=0;oldn=0
    for arm in ('solo','stock','candidate'):
        folder=d/arm;folder.mkdir(exist_ok=True)
        for u in range(4):
            for t in range(24):
                source=d/f'{arm}-{u}-{t}.f32';assert source.stat().st_size==4*128256
                h=sha(source);ledger[source.name]=h
                alias=folder/f'logits-{u*24+t}.f32'
                if not alias.exists():os.link(source,alias)
                if old and arm in ('stock','solo'):
                    ref=f'{"candidate" if arm=="stock" else arm}-{u}-{t}.f32'
                    oldmatch+=h==old[ref];oldn+=1
    if old:oldmatch+=ledger['prefix.f32']==old['prefix.f32'];oldn+=1
    save(d/'logit-hashes.json',ledger)
    quality={}
    for a,b in [('solo','stock'),('stock','candidate'),('solo','candidate')]:
        k=f'{a}-vs-{b}';subprocess.run([PIN/'score',d,'0','95',a,b,d/(k+'.csv')],check=True)
        rr=rows(d/(k+'.csv'));assert len(rr)==96
        quality[k]=dict(passed=sum(r['verdict']=='PASS' for r in rr),checked=96,finite=sum(r['finite']=='1' for r in rr),
                        top1_equal=sum(r['native_top1']==r['candidate_top1'] for r in rr),
                        max_kl=max(float(r['kl_nats']) for r in rr if r['finite']=='1'),
                        max_abs=max(float(r['max_abs']) for r in rr if r['finite']=='1'),
                        max_rms=max(float(r['rms']) for r in rr if r['finite']=='1'),
                        bit_identical=sum(ledger[f'{a}-{u}-{t}.f32']==ledger[f'{b}-{u}-{t}.f32'] for u in range(4) for t in range(24)))
    for arm in ('solo','stock','candidate'):
        folder=d/arm
        for p in folder.glob('logits-*.f32'):
            assert p.stat().st_nlink==2
            p.unlink()
        folder.rmdir()
    retrieval=[]
    for u in users:
        for mode in ('solo','stock','candidate'):
            scores=array.array('f',(d/f'{mode}-{u["user"]}-0.f32').read_bytes())
            if sys.byteorder!='little':scores.byteswap()
            idx=u['codeword_id'];target=scores[idx]
            retrieval.append(dict(user=u['user'],mode=mode,expected=u['codeword'],rank=1+sum((v>target) or (v==target and i<idx) for i,v in enumerate(scores))))
    write(d/'retrieval.csv',retrieval)
    rr=[r for r in rows(d/'arrivals.csv') if int(r['pair'])>=0]
    cc=[r for r in rows(d/'calls.csv') if int(r['pair'])>=0]
    iso=rows(d/'isolation.csv');checks=[r for r in iso if r['case']=='1']
    n=sum(u['private_question_tokens']-1 for u in users)
    assert len(rr)==12 and len(cc)==288 and len(checks)==2*n+4 and all(r['pass']=='true' for r in checks)
    assert sum(r['comparison']=='different' for r in checks)==3
    t={};us=[]
    for arm in ['stock','candidate']:
        a=[r for r in rr if r['route']==arm]
        b=[r for r in cc if r['route']==arm and int(r['call'])>1]
        assert len(a)==6 and len(b)==138 and sum(int(r['slot']) for r in a)==3
        ingest=1 if arm=='candidate' else 4
        assert all(int(r['ingest_submissions'])==ingest and int(r['response_submissions'])==24+ingest for r in a)
        for r in a:
            for u in users:us.append(dict(user=u['user'],question_tokens=u['private_question_tokens'],pair=r['pair'],route=arm,synchronous_first_logits_ns=r['hot_ttft_ns']))
        tt=[int(r['hot_ttft_ns']) for r in a];total=[int(r['batch_total_ns']) for r in a];private=[int(r['private_ingest_ns']) for r in a]
        t[arm]=dict(median_hot_ttft_ms=median(tt)/1e6,mean_hot_ttft_ms=mean(tt)/1e6,mean_response_ms=mean(total)/1e6,
                    median_ingest_ms=median(private)/1e6,mean_ingest_ms=mean(private)/1e6,mean_ingest_gpu_ms=mean(int(r['ingest_gpu_ns']) for r in a)/1e6,
                    p95_user_interval_ms=sorted(int(r['intercompletion_ns']) for r in b)[math.ceil(.95*len(b))-1]/1e6,
                    aggregate_tokens_s=96e9/mean(total),after_first_tokens_s=92e9/mean(x-y for x,y in zip(total,tt)),
                    ingest_submissions=ingest,response_submissions=24+ingest)
    write(d/'per-user-first.csv',us)
    pairs=[]
    for i in range(6):
        a={r['route']:r for r in rr if int(r['pair'])==i}
        assert int(a['candidate']['slot'])==(i+(scope=='confirm'))%2
        pairs.append(dict(pair=i,first_arm=a['stock']['route'] if a['stock']['slot']=='0' else 'candidate',**{key:(int(a['stock'][src])-int(a['candidate'][src]))/1e6 for key,src in [('ttft_saved_ms','hot_ttft_ns'),('ingest_saved_ms','private_ingest_ns'),('response_saved_ms','batch_total_ns')]}))
    write(d/'paired.csv',pairs)
    tt=mean(x['ttft_saved_ms'] for x in pairs);whole=mean(x['response_saved_ms'] for x in pairs)
    wins=sum(x['ttft_saved_ms']>0 for x in pairs)
    result=dict(scope=scope,fixture_sha256=sha(fixture/'fixture.json'),private_rows=n,counts=[u['private_question_tokens']-1 for u in users],stage_attempt=str(d),observations=6,
                cpu_solo_comparisons='solo stock on identical prefix and private token ledgers',timing=t,quality=quality,retrieval=retrieval,cold_prefix_s=int((d/'cold-prefix-ns.txt').read_text())/1e9,
                ttft_saved_ms=tt,ingest_saved_ms=mean(x['ingest_saved_ms'] for x in pairs),response_saved_ms=whole,ttft_wins=wins,response_wins=sum(x['response_saved_ms']>0 for x in pairs),
                timing_gate=wins>=5 and tt>0 and whole>0,quality_gate=all(v['passed']==96 for v in quality.values()) and oldmatch==oldn,old_output_hashes=[oldmatch,oldn],
                isolation=dict(checks=len(checks),passed=len(checks),different_rows_expected=3,identical_rows=len(checks)-3))
    save(d/'summary.json',result);save(R/(scope+'.json'),result)
    return result
def main():
    scope=sys.argv[1];assert scope in FIXTURES;fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock';assert os.path.samestat(os.fstat(fd),lock.stat())
    ready=read(R/'ready.json')
    for pins in (ready['sources'],read(FOUR/'ready.json')['inputs'],read(ARCH/'ready.json')['inputs']):
        for p,h in pins.items():assert sha(p)==h,p
    f=FIXTURES[scope];meta=read(f/'fixture.json')
    assert sha(f/'fixture.json')==ready['fixtures'][scope]
    for name,h in meta['ledger_hashes'].items():assert sha(f/name)==h,name
    results=R/'results'/scope;results.mkdir(parents=True,exist_ok=True)
    d=results/f'attempt-{1+len(list(results.glob("attempt-*")))}';d.mkdir()
    cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx8g','-cp',os.pathsep.join([str(R/'classes'),*ready['cp']]),
         'org.dynamisengine.nn.inference.llama31metal.BatchQuestions',str(MODEL),str(f),str(MSL),str(d),scope]
    save(d/'command.json',cmd)
    with (d/'java.log').open('w') as log:
        job=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,))
    if job.returncode:raise RuntimeError(f"Java {job.returncode}: "+(d/'java.log').read_text()[-2800:])
    out=analyze(scope,d)
    print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
