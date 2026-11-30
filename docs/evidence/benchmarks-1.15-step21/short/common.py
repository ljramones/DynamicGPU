from datetime import datetime, timezone
from pathlib import Path
import csv, hashlib, json, os, sys, tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'support'))
from step13_reference import Engine, MODEL
from score import metrics, logits, VOCAB
BASE=Path('/private/tmp/step20-kernels/subsets/only24/package')
PACKAGES=Path('/private/tmp/step21-kernels/packages')
NATIVE=Path('/private/tmp/nnjava-step14-4k/session/build/native')
THERMAL=Path('/private/tmp/step13-20261128/context/build/thermal')
FIX=ROOT/'fixtures'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,obj):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');t.replace(p)
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def write(p,items):
    if not items:return
    t=p.with_suffix('.writing')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in items for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(items)
    t.replace(p)
def utc():return datetime.now(timezone.utc).isoformat()
def log(*msg):print(utc(),*msg,flush=True)
def pin(items):
    for file,digest in items.items():
        if sha(file)!=digest:raise ValueError('Frozen input digest changed: '+str(file))
def lockfd():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/('dynamisgpu-step5-'+str(os.getuid())+'.lock')
    assert os.path.samestat(os.fstat(fd),lock.stat())
    return fd
def origins(folder,cp):
    mapping={'LlamaModel':0,'MetalGraph':0,'GpuCommandEncoder':1,'MetalDriver':2,'QuantizedGemm':3,'Rope':3,'AttentionF16':3,'BlockQuant':4,'Vector3f':5}
    got={r['class'].split('.')[-1]:Path(r['jar']).resolve() for r in rows(folder/'origins.csv')}
    assert got=={n:Path(cp[i]).resolve() for n,i in mapping.items()},got
def refs(depth):
    data=rows(FIX/('frozen-'+str(depth)+'.csv'))
    ret={(r['arm'],int(r['position'])):r['sha256'] for r in data if r['arm'] in ('stock','native') and r['fork']=='1'}
    assert len(ret)==258
    return ret
def orders(stage,fork):
    if stage=='mixed':return ['ACBDEF','EFDCBA','FEDBCA','ABCDFE']
    return ['CAB','ABC','BAC','CBA'] if fork==1 else ['ABC','CAB','CBA','BAC']
def specs(stage):
    return {k:(name,depth) for k,name,depth in [('A','stock',4096),('B','candidate',4096),('C','native',4096),('D','stock',32768),('E','candidate',32768),('F','native',32768)] if stage=='mixed' or depth==4096}
