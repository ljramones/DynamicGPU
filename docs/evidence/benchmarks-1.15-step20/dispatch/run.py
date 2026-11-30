"""Verify every one of the 32 real attention dispatches at each measured position and check its complete logits."""
from pathlib import Path
import os,sys,hashlib,csv,json,subprocess,tempfile
d=Path(__file__).resolve().parent; r=d.parent; k=Path('/private/tmp/step20-kernels/package'); m=Path('/private/tmp/step20-model')
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
fixture=sys.argv[1];depth=24574 if fixture=='seam24' else 32768
final='--final' in sys.argv[2:]
lo,hi=True,True
if final:
    selected=read(r/'results/selection.json');lo,hi=selected['adopt24'],selected['adopt32']
    k=Path(selected['selected_package'])
    assert k.parent.name in ('only24','only32') and (lo or hi)
fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
stock=read(k/'arms.json');pins=read(k/'artifacts.json')
for p,h in read(d/'build.json')['inputs'].items():assert sha(Path(p))==h,p
token=m/'fixtures'/(fixture+'.csv')
model=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
out=r/'results'/(('final-routes-' if final else 'routes-')+fixture);out.mkdir(exist_ok=True);attempt=out/f'attempt-{len(list(out.glob("attempt-*")))+1}';attempt.mkdir()
metadata=dict(fixture=fixture,depth=depth,token_sha256=sha(token),build_sha256=sha(d/'build.json'),jars={},checks={})
for arm in (['exact'] if final else ['stock','exact']):
    cp=stock[arm];metadata['jars'][arm]={str(p):sha(Path(p)) for p in cp}
    assert all(pins[p]==h for p,h in metadata['jars'][arm].items())
    # Use the first accepted ordinary process set. A failed set cannot supply an oracle.
    accepted=read(m/'results'/fixture/'summary.json')
    ref=Path(accepted['attempts'][0])/arm
    ordinary={int(v['position']):v['sha256'] for v in rows(m/'results'/fixture/'hashes.csv') if v['fork']=='1' and v['arm']==arm}
    assert all(sha(ref/f'logits-{pos}.f32')==digest for pos,digest in ordinary.items())
    metadata.setdefault('ordinary_ledgers',{})[arm]=str(ref)
    ledger=attempt/(arm+'.csv')
    cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-Ddynamisgpu.metal.library='+str(d/'libstep20observe.dylib'),'-cp',':'.join([str(d/'classes'),*cp]),'Observe',str(model),str(token),str(depth),str(ledger)]
    with (attempt/(arm+'.log')).open('w') as f:subprocess.run(cmd,pass_fds=(fd,),stdout=f,stderr=subprocess.STDOUT,check=True)
    rs=rows(ledger); assert len(rs)==len(rows(token))-depth+1
    for j,row in enumerate(rs):
        pos=depth-1+j;assert int(row['input_position'])==pos and row['sha256']==sha(ref/f'logits-{pos}.f32'),(arm,pos,'full logits')
        if j:
            keys=pos+1;exact=(32769<=keys<=32896) or (arm=='exact' and ((lo and 24575<=keys<=24702) or (hi and 32897<=keys<=33280)))
            splits=(keys+255)//256
            assert list(map(int,[row[x] for x in ['ordinary','exact','combine','visible_keys','split_keys','partitions','workgroups_per_layer','threads_per_group','all_dispatches']]))==[0 if exact else 32,32 if exact else 0,32,keys,256,splits,8*splits,128,418],(arm,keys,row)
    metadata['checks'][arm]=dict(vectors=len(rs),dispatches=32*(len(rs)-1),exact_dispatches=sum(int(x['exact']) for x in rs),ordinary_dispatches=sum(int(x['ordinary']) for x in rs),sha256=sha(ledger))
dump(attempt/'summary.json',metadata);dump(out/'summary.json',metadata);print(metadata['checks'],flush=True)
