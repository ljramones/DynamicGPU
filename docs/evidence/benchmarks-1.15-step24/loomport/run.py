"""Stable launcher for a serialized research stage."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
R=Path(__file__).resolve().parent
SRC=R/'source/tools/research/loom'
name=sys.argv[1]
allowed={'oracle','java-cpu','java-mps','calibrate-mps','timing','score'}
if name not in allowed:raise ValueError(name)
fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
assert os.path.samestat(os.fstat(fd),lock.stat())
env=dict(os.environ,LOOM_MODEL='/private/tmp/step23-arch/assets/loom',LOOM_BOOK='/private/tmp/step23-molt/sources/pg1661.txt',LOOM_ROOT=str(R),
         HF_HOME='/private/tmp/step23-arch/hf-cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_ENABLE_MPS_FALLBACK='0',PYTHONDONTWRITEBYTECODE='1')
out=R/'results'/name;out.mkdir(exist_ok=True,parents=True)
attempt=out/f'attempt-{len(list(out.glob("attempt-*")))+1}';attempt.mkdir()
py='/private/tmp/step23-arch/env5/bin/python'
if name=='oracle':cmd=[py,'-B',str(SRC/'verify/oracle.py'),str(attempt)]
elif name in ('timing','calibrate-mps'):cmd=[py,'-B',str(SRC/'verify/benchmark_loom.py'),name,str(attempt)]
elif name=='score':cmd=[py,'-B',str(SRC/'verify/score.py'),str(attempt)]
else:
    c=json.loads((R/'build/java.json').read_text())
    cmd=c+['org.dynamisengine.nn.research.loom.Verify',name[5:],str(attempt),str((R/'results/oracle/latest').resolve()),env['LOOM_MODEL']]
print('START',cmd,flush=True)
with (attempt/'stage.log').open('w') as f:
    proc=subprocess.run(cmd,cwd=SRC,env=env,pass_fds=(fd,),stdout=f,stderr=subprocess.STDOUT)
print((attempt/'stage.log').read_text()[-2000:],flush=True)
if proc.returncode:raise SystemExit(proc.returncode)
latest=out/'latest'; temp=out/'success';temp.symlink_to(attempt);temp.replace(latest)
