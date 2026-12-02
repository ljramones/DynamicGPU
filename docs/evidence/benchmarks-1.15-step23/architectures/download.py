"""Fetch the audited inference assets from their exact public HF git revisions."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
MODELS={
    'loop':('armenjeddi/LoopFormer-3block-8iterations','2b4fbaaf4e2510353ef7cfe07a07c671b5226739'),
    'pythia':('EleutherAI/pythia-2.8b','2a259cdd96a4beb1cdf467512e3904197345f6a9'),
    'loom':('Caiyun-AI/LoomPythia-2.8B','be28d5dc2f8754bca698e0685fb560b4b07bd53d'),
    'mhc':('Caiyun-AI/mHC-Pythia-2.8B','bdb878125bc78db18a493fa2552c8e5575511d4d'),
}
EXTRA={'loop':{'modeling_loopformer.py'},'pythia':set(),
       'loom':{'configuration_loompythia.py','modeling_loompythia.py'},
       'mhc':{'configuration_pythia_mhc.py','modeling_pythia_mhc.py'}}
REQUIRED={'model.safetensors','tokenizer.json','config.json','tokenizer_config.json'}
BASE=REQUIRED|{'README.md','merges.txt','vocab.json','special_tokens_map.json','generation_config.json'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,o):
    t=p.with_suffix('.writing');t.write_text(json.dumps(o,indent=2)+'\n');t.replace(p)
def fetch(key):
    name,revision=MODELS[key];d=ROOT/'assets'/key;d.mkdir(exist_ok=True)
    meta=ROOT/'meta';manifest=meta/(key+'-tree.json')
    u=f'https://huggingface.co/api/models/{name}/tree/{revision}'
    subprocess.run(['/usr/bin/curl','-fsSL','--retry','4','--max-time','90','-o',str(manifest),u],check=True)
    files=[x for x in json.loads(manifest.read_text()) if x['path'] in BASE|EXTRA[key]]
    assert REQUIRED|EXTRA[key]<={x['path'] for x in files}
    out={}
    for x in sorted(files,key=lambda row:row['size']):
        fn=x['path'];p=d/fn
        url=f'https://huggingface.co/{name}/resolve/{revision}/{fn}'
        if not p.is_file():
            temp=p.with_name(p.name+'.part')
            cmd=['/usr/bin/curl','--fail','--location','--silent','--show-error','--retry','5','--retry-all-errors','--connect-timeout','30','--speed-time','90','--speed-limit','1000','--max-time','7200','--output',str(temp)]
            if temp.exists() and temp.stat().st_size:cmd+=['-C','-']
            print(datetime.now(timezone.utc).isoformat(),key,fn,x['size'],flush=True)
            subprocess.run([*cmd,url],check=True)
            if temp.stat().st_size!=x['size']:raise ValueError((fn,x['size'],temp.stat().st_size))
            temp.replace(p)
        assert p.stat().st_size==x['size']
        digest=sha(p)
        if 'lfs' in x: assert digest==x['lfs']['oid']
        else: assert hashlib.sha1(b'blob '+str(x['size']).encode()+b'\x00'+p.read_bytes()).hexdigest()==x['oid']
        out[fn]={'sha256':digest,'size':x['size'],'git_object':x['oid']}
    save(meta/(key+'-verified.json'),{'repository':name,'revision':revision,'source':u,'files':out})
    print(datetime.now(timezone.utc).isoformat(),key,'verified',flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for task in [pool.submit(fetch,k) for k in (sys.argv[1:] or MODELS)]:task.result()
