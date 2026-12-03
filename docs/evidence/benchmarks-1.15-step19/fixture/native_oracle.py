"""Single frozen-reference capture. Acquire the same advisory hardware lock used by Step 18."""
from array import array
from datetime import datetime,timezone
from pathlib import Path
import csv,fcntl,hashlib,heapq,json,math,os,statistics,subprocess,tempfile
from contextlib import ExitStack
import sys

r=Path(__file__).resolve().parent
old=Path('/private/tmp/nnjava-step14-4k')
source=old/'repo/benchmarks/step13-context'
sys.path.insert(0,str(source))
from run import Engine,MODEL
d=32768;count=128;vocab=128256
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def now():return datetime.now(timezone.utc).isoformat()
def run():
    fixture=json.loads((r/'frozen.json').read_text());prior=json.loads((source/'fixtures/source.json').read_text())
    binary=old/'session/build/native'
    inputs={
        str(r/'tokens-32768.csv'):fixture['token_sha256'],
        str(r/'protocol.md'):fixture['protocol_sha256'],
        str(r/'input-excerpt.txt'):fixture['excerpt_sha256'],
        str(r/'prepare.py'):fixture['script_sha256'],
        str(MODEL):prior['checkpoint_sha256'],
        str(binary):json.loads((binary.parent/'build.json').read_text())['native_sha256'],
        '/opt/homebrew/opt/llama.cpp/lib/libllama.dylib':prior['libllama.dylib_sha256'],
        '/opt/homebrew/opt/ggml/libexec/libggml-metal.so':prior['libggml-metal.so_sha256']}
    assert all(sha(f)==s for f,s in inputs.items())
    with (r/'tokens-32768.csv').open() as s:
        ids=[int(x['input_token']) for x in csv.DictReader(s)]
    assert len(ids)==d+count
    out=r/'native';out.mkdir(exist_ok=False)
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    cmd=[str(binary),'context',str(MODEL),str(r/'tokens-32768.csv'),str(out),str(d)]
    print(now(),'waiting for benchmark lock',lock,flush=True)
    with lock.open('a') as handle:
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX)
        fd=handle.fileno();os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']=str(fd)
        receipt=dict(start=now(),hardware_lock=str(lock),command=cmd,pins=inputs,libllama_revision=prior['llama_cpp_revision'],native_script_sha256=sha(__file__),frozen_fixture_sha256=sha(r/'frozen.json'))
        save(r/'native-run.json',receipt);print(now(),'running native oracle',flush=True)
        with ExitStack() as stack:
            e=Engine(stack,cmd,out/'engine.log',fd);x=e.run('capture')
        assert e.proc.returncode==0, e.proc.returncode
        assert 'offloaded 33/33 layers to GPU' in (out/'engine.log').read_text()
        receipt.update(end=now(),exit_code=e.proc.returncode,capture_wall_ns=x[0],capture_hashing_in_timing=True);save(r/'native-run.json',receipt)
    rows=[]
    for pos in range(d-1,d+count):
        p=out/f'logits-{pos}.f32';raw=p.read_bytes()
        a=array('f');a.frombytes(raw)
        if sys.byteorder!='little':a.byteswap()
        assert len(a)==vocab and all(map(math.isfinite,a))
        first,second=heapq.nlargest(2,range(vocab),key=a.__getitem__)
        margin=a[first]-a[second]
        rows.append(dict(position=pos,input_token=ids[pos],next_input_token=(ids[pos+1] if pos+1<len(ids) else ''),native_top1=first,native_top2=second,margin=margin,within_0p10=(margin<=.1),next_token_correct=(int(ids[pos+1]==first) if pos+1<len(ids) else ''),sha256=hashlib.sha256(raw).hexdigest()))
    with (r/'native-vectors.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
    small=sorted(rows,key=lambda x:(x['margin'],x['position']))
    def sl(x):return dict(position=x['position'],top1=x['native_top1'],top2=x['native_top2'],margin=x['margin'])
    summary=dict(token_sha256=fixture['token_sha256'],vector_count=len(rows),vocabulary_size=vocab,vector_ledger_sha256=sha(r/'native-vectors.csv'),known_next_tokens=count,correct_next_tokens=sum(v['next_token_correct'] for v in rows[:-1]),minimum_margin=small[0]['margin'],median_margin=statistics.median(x['margin'] for x in rows),margin_le_0p10=[sl(x) for x in small if x['margin']<=.1],eight_smallest=[sl(x) for x in small[:8]])
    save(r/'native-summary.json',summary)
    print('Native conformance capture',len(rows),'vectors;',len(summary['margin_le_0p10']),'positions <=0.10 logits;',summary['correct_next_tokens'],'of 128 teacher-forced predictions.')
if __name__=='__main__': run()
