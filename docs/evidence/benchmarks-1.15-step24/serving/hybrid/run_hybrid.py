from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile
h=Path(__file__).resolve().parent;r=h.parent
assert json.loads((h/'decision.json').read_text())['execute']
fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']);assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
mode=sys.argv[-1];assert mode=='solo';stage=r/'results/hybrid';stage.mkdir(exist_ok=True)
dest=stage/('attempt-'+str(1+len(list(stage.glob('attempt-*')))));dest.mkdir()
cp=[h/'classes',r/'harnessclasses',r/'nnjava-serving.jar',*json.loads((r/'cp.json').read_text())]
model=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
args=['java','--enable-native-access=ALL-UNNAMED','-Xmx8g','-cp',os.pathsep.join(map(str,cp)),'org.dynamisengine.nn.inference.llama31metal.HybridServing',str(model),str(dest),'primary']
(dest/'command.json').write_text(json.dumps(args,indent=2))
with (dest/'java.log').open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,pass_fds=(fd,))
(stage/'latest.json').write_text(json.dumps({'attempt':str(dest)}))
