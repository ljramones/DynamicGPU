"""Measure individual attention dispatches between ordinary, full-vocabulary continuations."""
import csv,hashlib,json,os,sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean,median
sys.path.insert(0,'/private/tmp/step18-depth')
from depth import Engine,FIX,MODEL,write,sha
from profile_depths import running_brackets
root=Path(__file__).resolve().parents[1]
arm=sys.argv[1];dep=int(sys.argv[2])
tag='-repeat' if '--repeat' in sys.argv[3:] else ''
out=root/'results'/f'trace-{arm}-{dep}{tag}'
out.mkdir(parents=True,exist_ok=True)
if (out/'summary.json').exists():raise SystemExit('Trace already complete')
n=1+len(list(out.glob('attempt-*')));d=out/f'attempt-{n}';d.mkdir()
if arm=='stock':
 cp=json.loads(Path('/private/tmp/step18-joint/arms.json').read_text())['both']
else:
 cp=json.loads(Path('/private/tmp/step19-kernels/v2/arms.json').read_text())[arm]
oracle=Path('/private/tmp/step18-finaldepth/results/pair-1')/('A' if dep==4096 else 'C')
if arm=='wide':oracle=Path(sys.argv[3])
fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
os.environ['STEP19_ATTENTION_LABEL']={'stock':'attention.decode','exact':'attention.decode.exact256','wide':'attention.decode.wide512'}[arm]
os.environ['STEP19_SPLIT']='512' if arm=='wide' else '256'
meta=dict(arm=arm,depth=dep,expected_label=os.environ['STEP19_ATTENTION_LABEL'],split=int(os.environ['STEP19_SPLIT']),
    oracle=str(oracle),classpath_sha256={f:sha(Path(f)) for f in cp})
(d/'inputs.json').write_text(json.dumps(meta,indent=2))
seq=['warm','bench','sparse:0','bench','sparse:4','bench'];times=[]
with ExitStack() as stack:
 lib=root/'trace/bridge/libstep15metal.dylib'
 engine=Engine(stack,['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-Ddynamisgpu.metal.library='+str(lib),'-cp',':'.join([str(root/'trace/classes'),*cp]),'Timeline',MODEL,FIX/f'tokens-{dep}.csv',d,oracle,dep],d/'engine.log',fd)
 for word in seq: times.append(int(engine.send(word)[0]))
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
checks=[r for r in rows(d/'calls.csv') if r['request'].startswith('sparse')]
assert len(checks)==256
assert all([int(r[k]) for k in ['checked','dispatches','labels','weights','shapes','sampled']]==[1,418,418,225,65,8] for r in checks)
groups=defaultdict(list); roles=[]
for r in rows(d/'intervals.csv'):
 ord_=int(r['ordinal']);ns=int(r['end_ns'])-int(r['start_ns']);assert ns>0 and ord_%13 in (7,8)
 groups[int(r['trial']),ord_].append(ns)
for tr in sorted({t for t,_ in groups}):
 for k,name in [(7,'attention.decode'),(8,'attention.combine')]:
  avgs=[]
  for layer in range(32):
   sample=groups[tr,13*layer+k];assert len(sample)==16
   avgs.append(mean(sample)/1e6)
  roles.append(dict(trial=tr,role=name,ms_token=sum(avgs),samples=32*16))
br=running_brackets(times,seq)
write(out/'roles.csv',roles);write(out/'brackets.csv',br)
res=dict(**meta,attempt=n,roles={name:mean(r['ms_token'] for r in roles if r['role']==name) for name in ['attention.decode','attention.combine']},bracket_ratios=[r['ratio'] for r in br],hash_checks=256,brackets_pass=.9<=median(r['ratio'] for r in br)<=1.1 and all(.85<=r['ratio']<=1.15 for r in br))
(out/'summary.json').write_text(json.dumps(res,indent=2));print(json.dumps(res),flush=True)
