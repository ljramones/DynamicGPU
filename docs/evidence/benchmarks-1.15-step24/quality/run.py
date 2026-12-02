"""Launch a pinned local checkpoint within the parent's hardware lock."""
from pathlib import Path
import os,subprocess,sys,tempfile
from common import ROOT,OLD,read,write,sha,ARMS,PROSE
def main(key):
    assert key in ARMS
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    freeze=read(ROOT/'freeze.json')
    for p,h in freeze['files'].items():assert sha(ROOT/p)==h,p
    snap=read(OLD/'meta'/(key+'-verified.json'))
    for n,v in snap['files'].items():assert sha(OLD/'assets'/key/n)==v['sha256'],n
    out=ROOT/'results'/key;out.mkdir(parents=True,exist_ok=True)
    d=out/f'attempt-{len(list(out.glob("attempt-*")))+1}';d.mkdir()
    command=[str(OLD/'env5/bin/python'),'-B',str(ROOT/'evaluate.py'),key,str(d)]
    write(d/'inputs.json',dict(command=command,revision=snap['revision'],repo=snap['repository'],freeze=freeze,prose=sha(PROSE)))
    env=dict(os.environ,HF_HOME=str(OLD/'hf-cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTORCH_ENABLE_MPS_FALLBACK='0',PYTHONNOUSERSITE='1')
    with (d/'run.log').open('x') as log:code=subprocess.run(command,pass_fds=(fd,),env=env,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT).returncode
    if code:print((d/'run.log').read_text()[-3500:],flush=True);raise SystemExit(code)
    write(out/'latest.json',{'attempt':str(d),'summary':read(d/'summary.json')})
    print((d/'summary.json').read_text(),flush=True)
if __name__=='__main__':main(sys.argv[1])
