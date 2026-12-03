"""Single-lock, offline launcher for the checkpoint quality probes."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
from study import ROOT, MODELS, FIXTURES, digest, read, write
def main():
    if len(sys.argv) not in (2,3):raise ValueError('Usage: run.py pythia|loom|mhc|loop [screen|held]')
    key=sys.argv[1];scope=sys.argv[2] if len(sys.argv)==3 else 'screen'
    assert key in MODELS and scope in FIXTURES
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    path=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd),path.stat())
    snapshot=read(ROOT/'meta'/f'{key}-verified.json');assert snapshot['revision']==MODELS[key][1]
    for name,x in snapshot['files'].items():
        p=ROOT/'assets'/key/name
        assert p.stat().st_size==x['size'] and digest(p)==x['sha256'],name
    out=ROOT/'results'/scope/key;out.mkdir(parents=True,exist_ok=True)
    d=out/f'attempt-{1+len(list(out.glob("attempt-*")))}';d.mkdir()
    py=ROOT/('env4' if key=='loop' else 'env5')/'bin/python'
    env=dict(os.environ,HF_HOME=str(ROOT/'hf-cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
             TOKENIZERS_PARALLELISM='false',PYTHONNOUSERSITE='1',PYTORCH_ENABLE_MPS_FALLBACK='0')
    cmd=[str(py),'-B',str(ROOT/'evaluate.py'),key,scope,str(d)]
    write(d/'inputs.json',dict(command=cmd,model=MODELS[key],input_sha256=FIXTURES[scope][2],
                               code={p:digest(ROOT/p) for p in ('evaluate.py','study.py','run.py','protocol.md')},
                               local_models_only=True,device='mps',dtype='bfloat16',fallback=False))
    with (d/'run.log').open('w') as f:
        x=subprocess.run(cmd,cwd=ROOT,pass_fds=(fd,),env=env,stdout=f,stderr=subprocess.STDOUT)
    if x.returncode:
        print((d/'run.log').read_text()[-4500:],flush=True);raise SystemExit(x.returncode)
    report=read(d/'summary.json');write(out/'latest.json',{'attempt':str(d),'summary':report,'sha256':digest(d/'summary.json')})
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
