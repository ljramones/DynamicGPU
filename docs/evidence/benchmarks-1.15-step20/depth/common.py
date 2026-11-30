from datetime import datetime, timezone
from pathlib import Path
import csv, hashlib, json, os, subprocess, sys, tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'support'))
from step13_reference import Engine,MODEL
HIST=Path('/private/tmp/nnjava-step14-4k')
FIX=HIST/'repo/benchmarks/step13-context/fixtures'
NATIVE=HIST/'session/build/native'
RC=Path('/private/tmp/step19-kernels/rc')
M19=Path('/private/tmp/step19-model')
CP=json.loads((RC/'arms.json').read_text())['exact']
SPECS={'A':('nnjava',4096),'B':('llama',4096),'C':('nnjava',32768),'D':('llama',32768)}
def rows(file):
    with Path(file).open(newline='') as f:return list(csv.DictReader(f))
def write(file,rs):
    if not rs:return
    temp=Path(file).with_suffix('.writing')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)),lineterminator='\n');w.writeheader();w.writerows(rs)
    temp.replace(file)
def dump(file,obj):
    temp=Path(file).with_suffix('.writing');temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temp.replace(file)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def log(*args):print(utc(),*args,flush=True)
def lockfd():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']);p=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    if not os.path.samestat(os.fstat(fd),p.stat()):raise RuntimeError('Shared hardware lock missing')
    return fd
def expected(arm,depth):
    scope='legacy32' if depth==32768 else 'control4';name='exact' if arm=='nnjava' else 'native'
    h=rows(M19/'results'/scope/'hashes.csv')
    m={int(r['position']):r['sha256'] for r in h if r['fork']=='1' and r['arm']==name}
    assert len(m)==129 and min(m)==depth-1 and max(m)==depth+127
    return m
def pin(ledger):
    for p,h in ledger.items():
        if sha(p)!=h:raise ValueError('Input digest changed '+str(p))
def command(*args):
    p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    return p.stdout.strip() if p.returncode==0 else f'unavailable exit {p.returncode}'
def origins(folder):
    origin=rows(folder/'origins.csv');indices=[0,0,1,2,3,3,3,4,5];assert len(origin)==len(indices)
    if any(Path(r['jar']).resolve()!=Path(CP[i]).resolve() for r,i in zip(origin,indices)):
        raise ValueError('Loaded classes differ from pinned JARs')
def capture(d,engine,depth):
    rr=[]
    for p,h in expected(engine,depth).items():
        f=d/f'logits-{p}.f32'
        if f.stat().st_size!=128256*4:raise ValueError('Incomplete vector '+str(f))
        got=sha(f)
        if got!=h:raise ValueError('Capture differs from frozen Step19 reference '+str(f))
        rr.append(dict(engine=engine,depth=depth,position=p,sha256=got,reference_sha256=h))
    return rr
