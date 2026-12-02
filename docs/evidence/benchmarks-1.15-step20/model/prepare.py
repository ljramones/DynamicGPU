"""Extend both frozen Step 19 inputs, keeping the exact old prefix and all 128 suffix IDs."""
import csv,hashlib,json,re,subprocess
from pathlib import Path
from datetime import datetime,timezone
R=Path(__file__).resolve().parent
F=R/'fixtures'
OLD=Path('/private/tmp/nnjava-step14-4k/repo/benchmarks/step13-context/fixtures')
GPU=Path('/Users/larrymitchell/Dynamis/Layer2-Geometry-Animation/DynamisGPU')
INDEP=Path('/private/tmp/step19-fixture')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readids(p):
 with p.open() as f:return [int(x['input_token']) for x in csv.DictReader(f)]
def ids(buf):
 p=subprocess.run(['/opt/homebrew/bin/llama-tokenize','-m',json.loads((OLD/'source.json').read_text())['checkpoint_local'],'--stdin','--ids','--no-parse-special','--no-escape','--offline','-ngl','0'],input=buf,capture_output=True,check=True)
 return json.loads(p.stdout)
def csvfile(name,t):
 p=F/(name+'.csv')
 with p.open('w') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(['position','input_token']);w.writerows(enumerate(t))
 return p
s=json.loads((OLD/'source.json').read_text())
rev=s['prompt_git_revision']
texts=[subprocess.check_output(['git','-C',str(GPU),'show',rev+':'+name]).decode() for name in ['README.md','docs/primitives.md']]
buf=('\n\n'.join(texts))[:40000].encode()
assert hashlib.sha256(buf).hexdigest()==s['prompt.txt_sha256']
short=ids(buf)
legacy=readids(OLD/'tokens-32768.csv')
assert short[:4224]==readids(OLD/'tokens-4096.csv') and legacy[-4223:]==short[1:4224]
legacy+=short[4224:4608]
assert len(legacy)==33280
indep=ids((INDEP/'input-excerpt.txt').read_bytes())[:33280]
assert len(indep)==33280 and indep[:32896]==readids(INDEP/'tokens-32768.csv')
# Same independent passage around the lower seam. No continuation from a separate source is spliced in.
samples=[('legacy32',32768,legacy),('independent32',32768,indep),('seam24',24574,indep[:24574+128])]
meta={}
for name,depth,words in samples:
 assert words[0]==128000 and all(0<=v<128000 for v in words[1:])
 p=csvfile(name,words)
 meta[name]=dict(sha256=sha(p),depth=depth,steps=len(words)-depth,prior_count=32896 if depth==32768 else 0,first_new_visible=depth+1,last_visible=len(words))
meta.update(legacy_prompt=dict(git_revision=rev,source_sha256=hashlib.sha256(buf).hexdigest(),prior_original_sha256=sha(OLD/'tokens-32768.csv')),independent_passage=dict(source_sha256=sha(INDEP/'input-excerpt.txt'),prior_sherlock_sha256=sha(INDEP/'tokens-32768.csv')),checkpoint_sha256=s['checkpoint_sha256'],native_revision=s['llama_cpp_revision'])
(F/'fixtures.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps(meta,indent=2))
