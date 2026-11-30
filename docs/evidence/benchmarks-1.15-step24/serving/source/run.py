import hashlib,json,os,csv,tempfile,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parent
fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
if sys.argv[1]=='solo':
 import runpy
 runpy.run_path(str(R/'hybrid/run_hybrid.py'),run_name='__main__');sys.exit(0)
mode=sys.argv[1];assert mode in ('boundary','primary','confirm','legacy','closure','solo')
d=R/'results'/mode;d.mkdir(parents=True,exist_ok=True)
out=d/('attempt-'+str(1+len(list(d.glob('attempt-*')))));out.mkdir()
cp=[str(R/'harnessclasses'),str(R/'nnjava-serving.jar'),*json.loads((R/'cp.json').read_text())]
if mode=='boundary':cp.insert(0,str(R/'diag'))
base='org.dynamisengine.nn.inference.llama31metal.'
model=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx8g']
opts=[]
if mode=='boundary':
 for key in ('ordinary','packed'):(out/key).mkdir()
 args=[base+'Boundary',str(model),str(out)]
elif mode=='legacy':
 args=[base+'LegacyDelivery',str(model),str(out)]
 cp[:0]=['/private/tmp/step23-private/classes','/private/tmp/step22-four/classes','/private/tmp/step18-joint/jars/nnjava-gguf-metal-batched.jar']
else:
 args=[base+'Serving',str(model),str(out),mode]
 if mode=='primary': opts=['-Ddynamisgpu.metal.library='+str(R/'native/libdynamis_metal.dylib')]
cmd+=opts+['-cp',os.pathsep.join(cp),*args]
env=dict(os.environ,STEP24_GPU_TRACE=str(out/'native.csv'))
(out/'command.json').write_text(json.dumps(cmd,indent=2))
with (out/'java.log').open('w') as log:
 code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,pass_fds=(fd,)).returncode
if code:raise RuntimeError(f'Java exit {code} in {out}: '+(out/'java.log').read_text()[-1700:])
if mode=='boundary':
 n=int((out/'quality-rows.txt').read_text())
 subprocess.run(['/private/tmp/step22-pinned/score',str(out),'0',str(n-1),'ordinary','packed',str(out/'quality.csv')],check=True)
 with (out/'quality.csv').open() as f:rows=list(csv.DictReader(f))
 assert len(rows)==n and all(rr['verdict']=='PASS' for rr in rows),out
 print('Boundary full-vocabulary pairs:',n,flush=True)
(d/'latest.json').write_text(json.dumps({'attempt':str(out)}))
print(out,flush=True)
