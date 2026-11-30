"""Paired synchronous full-model forked-session measurement and frozen logit checks."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parent
PIN=Path('/private/tmp/step22-pinned')
FIX=PIN/'fixtures/independent32.csv'
MODEL=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def rows(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))
def p95(values): return sorted(values)[math.ceil(.95*len(values))-1]
def analyze(d):
    expected={int(x['position']):x['step21'] for x in rows(PIN/'fixtures/independent32-hashes.csv')}
    assert sha(d/'prefix.f32')==expected[32767]
    assert all(sha(d/f'solo-0-{t}.f32')==expected[32768+t] for t in range(24))
    manifest={}
    for mode in ('solo','stock','candidate'):
        folder=d/mode
        folder.mkdir(exist_ok=True)
        for user in range(4):
            for step in range(24):
                source=d/f'{mode}-{user}-{step}.f32'
                assert source.stat().st_size==128256*4
                alias=folder/f'logits-{user*24+step}.f32'
                if not alias.exists(): os.link(source,alias)
                manifest[source.name]=sha(source)
    # The aliases are hard links; keeping only the original files after scoring saves archive duplication.
    quality={}
    for a,b in [('solo','stock'),('stock','candidate'),('solo','candidate')]:
        k=f'{a}-vs-{b}'
        subprocess.run([PIN/'score',d,'0','95',a,b,d/(k+'.csv')],check=True)
        rr=rows(d/(k+'.csv'))
        assert len(rr)==96 and all(x['finite']=='1' for x in rr)
        quality[k]=dict(passed=sum(x['verdict']=='PASS' for x in rr),total=len(rr),
                        top1_equal=sum(x['native_top1']==x['candidate_top1'] for x in rr),max_kl=max(float(x['kl_nats']) for x in rr),
                        max_abs=max(float(x['max_abs']) for x in rr),max_rms=max(float(x['rms']) for x in rr),
                        bit_identical=sum(manifest[f'{a}-{u}-{r}.f32']==manifest[f'{b}-{u}-{r}.f32'] for u in range(4) for r in range(24)))
    (d/'logit-hashes.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for mode in ('solo','stock','candidate'):
        for link in (d/mode).glob('logits-*.f32'):
            assert link.stat().st_nlink>=2
            link.unlink()
        (d/mode).rmdir()
    arrivals=[x for x in rows(d/'arrivals.csv') if int(x['pair'])>=0]
    calls=[x for x in rows(d/'calls.csv') if int(x['pair'])>=0]
    assert len(arrivals)==12 and len(calls)==12*24
    timing={}
    for mode in ('stock','candidate'):
        a=[x for x in arrivals if x['route']==mode]
        c=[x for x in calls if x['route']==mode and int(x['call'])>1]
        assert len(a)==6 and len(c)==6*23 and sum(int(x['slot']) for x in a)==3
        timing[mode]=dict(output_tokens_s=1e9*96/st.mean(int(x['batch_total_ns']) for x in a),
                          mean_response_ms=st.mean(int(x['batch_total_ns']) for x in a)/1e6,
                          median_hot_ttft_ms=st.median(int(x['hot_ttft_ns']) for x in a)/1e6,
                          p95_user_interval_ms=p95([int(x['batch_ns']) for x in c])/1e6)
    pair=[(int(next(x for x in arrivals if int(x['pair'])==n and x['route']=='stock')['batch_total_ns'])-
           int(next(x for x in arrivals if int(x['pair'])==n and x['route']=='candidate')['batch_total_ns']))/1e6 for n in range(6)]
    result=dict(complete=True,attempt=str(d),timing=timing,quality=quality,
                response_savings_ms=pair,faster_pairs=sum(x>0 for x in pair),cold_prefix_s=int((d/'cold-prefix-ns.txt').read_text())/1e9)
    for p in (d/'summary.json',ROOT/'summary.json'): p.write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    path=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd),path.stat())
    ready=json.loads((ROOT/'ready.json').read_text())
    for source,digest in ready['inputs'].items(): assert sha(source)==digest,source
    out=ROOT/'results';out.mkdir(exist_ok=True)
    d=out/f'attempt-{1+len(list(out.glob("attempt-*")))}';d.mkdir()
    command=['java','--enable-native-access=ALL-UNNAMED','-Xmx8g','-cp',os.pathsep.join([str(ROOT/'classes'),*ready['cp']]),
             'org.dynamisengine.nn.inference.llama31metal.FourRequests',str(MODEL),str(FIX),'/private/tmp/step22-shared/cascade.metal',str(d)]
    (d/'command.json').write_text(json.dumps(command,indent=2)+'\n')
    with (d/'java.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,pass_fds=(fd,))
    print(json.dumps(analyze(d),indent=2),flush=True)
if __name__=='__main__': main()
