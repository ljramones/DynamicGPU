"""Hardware execution and scoring of the frozen held-out four-request confirmation."""
import array
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parent
PIN=Path('/private/tmp/step22-pinned')
MODEL=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def p95(v):return sorted(v)[math.ceil(.95*len(v))-1]
def csvout(p,rr):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,rr[0].keys());w.writeheader();w.writerows(rr)
def all_logits(p):
    a=array.array('f')
    with p.open('rb') as f:a.fromfile(f,128256);assert not f.read(1)
    if sys.byteorder!='little': a.byteswap()
    return a
def score(d):
    fix=read(ROOT/'fixture/fixture.json')
    manifest={'prefix.f32':sha(d/'prefix.f32')}
    for mode in ('solo','stock','candidate'):
        aliases=d/mode;aliases.mkdir()
        for u in range(4):
            for t in range(24):
                orig=d/f'{mode}-{u}-{t}.f32'
                assert orig.stat().st_size==128256*4
                os.link(orig,aliases/f'logits-{u*24+t}.f32');manifest[orig.name]=sha(orig)
    quality={}
    for a,b in [('solo','stock'),('stock','candidate'),('solo','candidate')]:
        k=f'{a}-vs-{b}'
        subprocess.run([PIN/'score',d,'0','95',a,b,d/(k+'.csv')],check=True)
        rr=rows(d/(k+'.csv'))
        assert len(rr)==96 and all(x['finite']=='1' for x in rr)
        quality[k]=dict(passed=sum(x['verdict']=='PASS' for x in rr),total=len(rr),top1_equal=sum(x['native_top1']==x['candidate_top1'] for x in rr),max_kl=max(float(x['kl_nats']) for x in rr),max_abs=max(float(x['max_abs']) for x in rr),max_rms=max(float(x['rms']) for x in rr),bit_identical=sum(manifest[f'{a}-{u}-{t}.f32']==manifest[f'{b}-{u}-{t}.f32'] for u in range(4) for t in range(24)))
    save(d/'logit-hashes.json',manifest)
    for mode in ('solo','stock','candidate'):
        for alias in (d/mode).glob('logits-*.f32'):
            assert alias.stat().st_nlink==2
            alias.unlink()
        (d/mode).rmdir()
    retrieval=[]
    for user in fix['users']:
        u=user['user'];token=user['codeword_id']
        for mode in ('solo','stock','candidate'):
            a=all_logits(d/f'{mode}-{u}-0.f32')
            val=a[token];best=max(range(len(a)),key=a.__getitem__)
            rank=1+sum(x>val or (x==val and i<token) for i,x in enumerate(a))
            retrieval.append(dict(user=u,mode=mode,record=user['key'],position=user['record_first_token'],question_tokens=user['private_question_tokens'],expected=user['codeword'],expected_id=token,rank=rank,top1_id=best,gap_to_top1_logit=a[best]-val))
    csvout(d/'retrieval.csv',retrieval)
    arrivals=[x for x in rows(d/'arrivals.csv') if int(x['pair'])>=0]
    calls=[x for x in rows(d/'calls.csv') if int(x['pair'])>=0]
    assert len(arrivals)==12 and len(calls)==288
    assert all(int(r['verified_prefix_pages'])==512 for r in rows(d/'pages.csv'))
    timing={}
    for mode in ('stock','candidate'):
        a=[x for x in arrivals if x['route']==mode];c=[x for x in calls if x['route']==mode and int(x['call'])>1]
        assert len(a)==6 and len(c)==6*23 and sum(int(x['slot']) for x in a)==3
        ttft=[int(x['hot_ttft_ns']) for x in a];tot=[int(x['batch_total_ns']) for x in a]
        timing[mode]=dict(output_tokens_s=96e9/st.mean(tot),mean_response_ms=st.mean(tot)/1e6,median_hot_ttft_ms=st.median(ttft)/1e6,
                          p95_user_interval_ms=p95([int(x['intercompletion_ns']) for x in c])/1e6,
                          median_private_ingest_ms=st.median(int(x['private_ingest_ns']) for x in a)/1e6,
                          post_first_output_tokens_s=92e9/st.mean(t-f for t,f in zip(tot,ttft)))
    differences=[]
    for n in range(6):
        a={x['route']:x for x in arrivals if int(x['pair'])==n}
        assert a['candidate']['slot']==str(n%2)
        differences.append((int(a['stock']['batch_total_ns'])-int(a['candidate']['batch_total_ns']))/1e6)
    wins=sum(x>0 for x in differences)
    result=dict(complete=True,attempt=str(d),timing=timing,quality=quality,retrieval=retrieval,response_savings_ms=differences,faster_pairs=wins,cold_prefix_s=int((d/'cold-prefix-ns.txt').read_text())/1e9,
                timing_gate=wins>=5 and st.mean(differences)>0,quality_gate=all(x['passed']==x['total'] for x in quality.values()))
    save(d/'summary.json',result);save(ROOT/'summary.json',result)
    lines=['# Four real requests on a held-out shared document','',
           'One resident Llama 3.1 8B Instruct Q4_K_M checkpoint processed four simultaneous independent questions about a fresh 32,768-token document. Each branch inherited the same 512 physical KV pages across all 32 layers. One branch-specific question and 24 full-vocabulary responses were processed per user. Reusing the Step 21 batched baseline and the Step 22 shared-prefix shader held all other model work constant.','',
           '| Synchronous four-user measurement | Batched stock | Shared attention |','|---|---:|---:|']
    for key,desc in [('median_hot_ttft_ms','Median hot time to first returned logits, ms'),('median_private_ingest_ms','Median private prompt ingestion before final prompt token, ms'),('p95_user_interval_ms','p95 interval between subsequent output completions, ms'),('mean_response_ms','Mean whole four-user response, ms'),('output_tokens_s','Aggregate output positions/s including private questions'),('post_first_output_tokens_s','Aggregate output positions/s after first response')]:
        lines.append(f"| {desc} | {timing['stock'][key]:.2f} | {timing['candidate'][key]:.2f} |")
    lines+=['',f"The timing gate **{'passed' if result['timing_gate'] else 'did not pass'}**. The candidate won {wins}/6 complete response pairs and saved {st.mean(differences):.1f} ms per four-user response on average. The resident-model cold 32K prefill was {result['cold_prefix_s']:.2f} s (one observation). Hot arrival includes four forks and ingestion of the entire private questions up to completed full-vocabulary readback. The p95 uses 138 call-to-call completion intervals per arm; all users complete together. Both routes execute the same four separate vocabulary projections per batch. This trial measures synchronous teacher forcing and excludes tokenization, sampling and queueing.",'',
           '| Full-vocabulary comparison | All gates | Same top token | Bit-identical | Max KL |','|---|---:|---:|---:|---:|']
    for name,q in quality.items():
        lines.append(f"| {name} | {q['passed']}/96 | {q['top1_equal']}/96 | {q['bit_identical']}/96 | {q['max_kl']:.5g} |")
    lines+=['','| Record position | Asked-for word | Question tokens | Solo rank | Batched stock rank | Shared rank |','|---:|---|---:|---:|---:|---:|']
    for user in fix['users']:
        rr={x['mode']:x['rank'] for x in retrieval if x['user']==user['user']}
        lines.append(f"| {user['record_first_token']} | {user['codeword']} | {user['private_question_tokens']} | {rr['solo']} | {rr['stock']} | {rr['candidate']} |")
    lines+=['','Each rank uses the result after the final private-question token, before feeding the target word. Four solo stock branches supply independent comparison vectors on the identical token IDs. The shared shader rounds prefix probabilities to FP16 and can change logits. This is a test-only four-request integration on one new prefix.','']
    (ROOT/'findings.md').write_text('\n'.join(lines))
    return result
def archive(d):
    files={p.name:p for p in [ROOT/'run.py',ROOT/'fixture.py',ROOT/'protocol.md',ROOT/'prepare.py',ROOT/'ready.json',ROOT/'findings.md',ROOT/'excerpt-LICENSE.txt']}
    for p in (ROOT/'src').glob('*.java'):files['source/'+p.name]=p
    for p in (ROOT/'fixture').glob('*'):
        if p.suffix!='.ids':files['fixture/'+p.name]=p
    for p in d.iterdir():
        if p.is_file() and p.suffix!='.f32':files['results/'+p.name]=p
    for p in [ROOT.parent/'graph.patch',ROOT.parent/'src/SharedModelAttention.java',Path('/private/tmp/step22-shared/sealed/SharedPrefixProbe.java'),Path('/private/tmp/step22-shared/sealed/cascade.metal'),PIN/'score.cpp',ROOT.parent/'ready.json']:
        files['reused/'+p.name]=p
    path=ROOT/'Step22-four-facts-review.zip'
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for key,p in sorted(files.items()):z.write(p,key)
        z.writestr('SHA256SUMS',''.join(f'{sha(p)}  {k}\n' for k,p in sorted(files.items())))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for line in z.read('SHA256SUMS').decode().splitlines():
            h,k=line.split('  ',1);assert hashlib.sha256(z.read(k)).hexdigest()==h
    print('verified compact archive',path,path.stat().st_size,sha(path),flush=True)
def main():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    ready=read(ROOT/'ready.json')
    for manifest in (ready,read(ROOT.parent/'ready.json')):
        for p,h in manifest['inputs'].items():assert sha(p)==h,p
    out=ROOT/'results';out.mkdir(exist_ok=True);d=out/f'attempt-{1+len(list(out.glob("attempt-*")))}';d.mkdir()
    cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx8g','-cp',os.pathsep.join([str(ROOT/'classes'),*ready['cp']]),'org.dynamisengine.nn.inference.llama31metal.FourFacts',str(MODEL),str(ROOT/'fixture'),'/private/tmp/step22-shared/cascade.metal',str(d)]
    save(d/'command.json',cmd)
    with (d/'java.log').open('w') as f:
        rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,pass_fds=(fd,)).returncode
    if rc:raise RuntimeError(f'Java exited {rc}: '+(d/'java.log').read_text()[-3000:])
    score(d);archive(d);print((ROOT/'findings.md').read_text(),flush=True)
if __name__=='__main__':main()
