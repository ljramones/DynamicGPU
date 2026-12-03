"""Run the already frozen secondary same-resident 4K comparison when clean mixed exact4 misses."""
import subprocess,sys
from pathlib import Path
from build import ROOT,read,sha,write
from probe import lockfd
name=sys.argv[1];assert name in ('only4','both');fd=lockfd()
for f,h in read(ROOT/'group-ready.json')['files'].items():assert sha(f)==h,f
short=Path('/private/tmp/step21-short')
mixed=short/'results'/('mixed-'+name)/'summary.json'
m=read(mixed);assert m['stage']=='mixed' and not m['passed']
probe=read(ROOT/'results/group4/summary.json');assert probe['status']=='pass'
subprocess.run([sys.executable,'-B',short/'conditional_group.py','--package',ROOT/'packages/bench2','--mixed-summary',mixed],pass_fds=(fd,),check=True)
summary=short/'results/group4/summary.json'
write(ROOT/'results/group4/model-screen.json',dict(mixed_source=str(mixed),mixed_sha256=sha(mixed),isolated_source=probe['attempt'],model=str(summary),model_sha256=sha(summary),passed=read(summary)['passed']))
