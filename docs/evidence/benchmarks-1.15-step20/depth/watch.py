import sys,subprocess,time
from common import ROOT,dump,utc
need=[ROOT/'results/schedule/summary.json',*(ROOT/'results/profile'/n/'complete.json' for n in ('nnjava','llama'))]
while not all(x.exists() for x in need):time.sleep(5)
with (ROOT/'verification.log').open('w') as f:
 p=subprocess.run([sys.executable,'-B',str(ROOT/'review.py')],stdout=f,stderr=subprocess.STDOUT)
dump(ROOT/'completion.json',dict(exit=p.returncode,finished=utc(),log=str(ROOT/'verification.log')))
sys.exit(p.returncode)
