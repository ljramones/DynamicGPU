"""Shared immutable inputs, lock validation, real-model protocol and evidence helpers."""
from contextlib import ExitStack
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
OLD=Path('/private/tmp/step20-model')
KERNEL=Path('/private/tmp/step21-kernels/packages/bench')
BASE=Path('/private/tmp/step20-kernels/subsets/only24/package')
MODEL=Path('/Users/larrymitchell/.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29')
THERMAL=Path('/private/tmp/step13-20261128/context/build/thermal')
FIX=OLD/'fixtures'
SCOPES=('legacy32','independent32')
DEPTH=32768
STEPS=512
WINDOWS={'response':(0,512),'1-128':(0,128),'129-256':(128,256),'257-384':(256,384),'385-512':(384,512),'129-512':(128,512)}
sys.path.insert(0,str(OLD/'support'))
from step13_reference import Engine
def read(p):return json.loads(Path(p).read_text())
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');t.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def write(p,items):
    if not items:raise ValueError(p)
    t=p.with_suffix('.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,items[0].keys(),lineterminator='\n');w.writeheader();w.writerows(items)
    t.replace(p)
def now():return datetime.now(timezone.utc).isoformat()
def note(*xs):print(now(),*xs,flush=True)
def lockfd():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    if not os.path.samestat(os.fstat(fd),lock.stat()):raise RuntimeError('Missing hardware benchmark lock')
    return fd
def checkseal():
    seal=read(ROOT/'ready.json')
    for name,h in seal['pins'].items():
        if sha(name)!=h:raise RuntimeError('Frozen input changed '+name)
    assert sha(MODEL)==MODEL.name.split('-',1)[1]
    return sha(ROOT/'ready.json')
def package(path):
    path=Path(path);arms=read(path/'arms.json');base=read(BASE/'arms.json')['exact']
    pins=read(path/'artifacts.json')
    assert set(arms)=={'stock','exact'}
    for a,cp in arms.items():
        assert len(cp)==len(base)
        for i,f in enumerate(cp):
            h=sha(f);assert h==pins[f],f
            if i!=3 or a=='stock':assert h==sha(base[i]),f
    return arms
def verify_origins(folder,cp):
    origins={'LlamaModel':0,'MetalGraph':0,'GpuCommandEncoder':1,'MetalDriver':2,'QuantizedGemm':3,'Rope':3,'AttentionF16':3,'BlockQuant':4,'Vector3f':5}
    found={x['class'].rsplit('.',1)[-1]:Path(x['jar']).resolve() for x in rows(folder/'origins.csv')}
    assert found=={k:Path(cp[i]).resolve() for k,i in origins.items()},found
def engine(stack,folder,scope,cp,keys,fd):
    folder.mkdir()
    write(folder/'key.csv',[{'ticket':k,'route':v} for k,v in keys.items()])
    cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',':'.join([str(ROOT/'classes'),*cp]),'Resident21',MODEL,FIX/(scope+'.csv'),folder,DEPTH,STEPS,folder/'key.csv']
    save(folder/'command.json',list(map(str,cmd)))
    worker=Engine(stack,cmd,folder/'engine.log',fd)
    verify_origins(folder,cp)
    return worker
def run_response(worker,kind,ticket):
    total,*ns=map(int,worker.send(kind+'.'+ticket))
    assert len(ns)==STEPS and min(ns)>0 and total>=sum(ns)
    if kind=='bench':assert sum(ns)>=.98*total
    return total,ns
def capture(folder,worker,ticket,scope,arm):
    expected={int(v['position']):v['sha256'] for v in rows(OLD/'results'/scope/'hashes.csv') if v['fork']=='1' and v['arm']=='stock'}
    native={int(v['position']):v for v in rows(OLD/'results'/scope/'agreement.csv') if v['fork']=='1' and v['arm']=='stock'}
    run_response(worker,'warm',ticket);run_response(worker,'capture',ticket)
    out=[]
    for i in range(DEPTH-1,DEPTH+STEPS):
        p=folder/'prefix.f32' if i==DEPTH-1 else folder/ticket/f'logits-{i}.f32'
        assert p.stat().st_size==4*128256 and native[i]['verdict']=='PASS',i
        h=sha(p)
        out.append(dict(arm=arm,ticket=ticket,position=i,sha256=h,stock_sha256=expected[i],identical=h==expected[i],prior_native_kl=native[i]['kl_ref_candidate_nats'],prior_native_verdict=native[i]['verdict']))
    return out
def maps(folder):
    data=rows(folder/'maps.csv')
    assert len({x['prefix_hash'] for x in data})==1 and all(x['prefix_pages']=='512' and x['end_pages']=='520' for x in data)
    assert all(len(x['suffix_pages'].split(':'))==8 for x in data)
    timed=[x for x in data if not x['command'].startswith('warm.')]
    matched=len({(x['end_hash'],x['suffix_pages']) for x in timed})==1
    warm=[x for x in data if x['command'].startswith('warm.')]
    matched=matched and len(warm)==len(timed) and all(w['command'].split('.')[1]==t['command'].split('.')[1] for w,t in zip(warm,timed))
    checks=rows(folder/'capture-append.csv')
    for x in checks:
        n=(int(x['call'])-1)//64+1
        assert int(x['pages'])==512+n and int(x['visible_keys'])==DEPTH+int(x['call'])
        assert x['suffix_pages']==':'.join(timed[0]['suffix_pages'].split(':')[:n])
    match_capture=all(len({x['map_hash'] for x in checks if int(x['call'])==i})==1 for i in range(1,STEPS,64))
    return dict(matched=matched and match_capture,prefix_hash=data[0]['prefix_hash'],end_hashes=sorted({x['end_hash'] for x in timed}),suffixes=sorted({x['suffix_pages'] for x in timed}),capture_append_observations=len(checks),timed_or_capture=len(timed))
def ms_windows(total,ns):
    return {k:(total/STEPS if k=='response' else sum(ns[a:b])/(b-a))/1e6 for k,(a,b) in WINDOWS.items()}
def state():
    p=subprocess.run([THERMAL],capture_output=True,text=True,check=True)
    return p.stdout.strip()
def new_attempt(root):
    root.mkdir(parents=True,exist_ok=True);d=root/f'attempt-{1+len(list(root.glob("attempt-*")))}';d.mkdir();return d
def reusable(base,details):
    for p in sorted(base.glob('attempt-*/complete.json')):
        j=read(p)
        if j['inputs']==details and all(sha(p.parent/f)==h for f,h in j['ledgers'].items()):return p.parent
    return None
