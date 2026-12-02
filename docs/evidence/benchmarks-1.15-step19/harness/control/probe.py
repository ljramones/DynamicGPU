from pathlib import Path
import os,json,csv,sys,subprocess,hashlib
from statistics import median
root=Path(__file__).resolve().parents[1];out=root/'results/isolated';out.mkdir(exist_ok=True)
f=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
cp=json.loads(Path('/private/tmp/step19-kernels/v2/crossover.json').read_text())
if isinstance(cp,dict):cp=cp['crossover']
meta={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in cp}
(out/'inputs.json').write_text(json.dumps(meta,indent=2))
for fork in [1,2]:
 d=out/f'seed-{fork}'
 if (d/'complete.json').exists():continue
 d.mkdir(exist_ok=True); attempt=d/('attempt-'+str(len(list(d.glob('attempt-*')))+1));attempt.mkdir()
 with (attempt/'log.txt').open('w') as s:
    proc=subprocess.run(['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',':'.join([str(root/'probe/classes'),*cp]),'org.dynamisengine.gpu.primitives.Probe',str(attempt),str(fork)],stdout=s,stderr=subprocess.STDOUT,pass_fds=(f,))
 if proc.returncode:raise RuntimeError((attempt/'log.txt').read_text()[-1400:])
 rows=list(csv.DictReader((attempt/'checks.csv').open()));assert len(rows)==4*129*3
 decisions=[]
 ts=list(csv.DictReader((attempt/'timings.csv').open()));assert len(ts)==4*6*3
 for depth in ('4096','32768'):
  for layout in ('linear','fragmented'):
   a=[v for v in ts if v['depth']==depth and v['layout']==layout]
   for target in ('1','2'):
    ctrl=[int(v['gpu_ns']) for v in a if v['arm']=='0'];cand=[int(v['gpu_ns']) for v in a if v['arm']==target]
    values=[v for v in rows if v['arm']==target and v['layout']==layout and int(depth)<=int(v['keys'])<=int(depth)+128]
    decisions.append(dict(seed=fork,depth=depth,layout=layout,arm=target,median_gpu_ratio=median(y/x for x,y in zip(ctrl,cand)),wins=sum(y<x for x,y in zip(ctrl,cand)),changed_half_values=sum(int(v['changed_half_values']) for v in values),values=sum(int(v['values']) for v in values),max_cpu_error=max(float(v['max_absolute_cpu_error']) for v in values)))
 (d/'complete.json').write_text(json.dumps(dict(attempt=str(attempt),rows=decisions),indent=2))
allrows=sum([json.loads((out/f'seed-{i}/complete.json').read_text())['rows'] for i in (1,2)],[])
(out/'summary.json').write_text(json.dumps(allrows,indent=2))
