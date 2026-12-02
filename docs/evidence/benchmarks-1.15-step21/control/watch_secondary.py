"""Honor the clean-package fallback protocol if an initially successful exact route loses confirmation."""
from qualify_ranges import ROOT,S,K,PACKAGES,OUT,QUEUE,read,queue,wait
import time,subprocess,sys
while not (ROOT/'results/selection.json').exists():
    misses=[]
    for name in ('only4','both'):
        p=S/'results'/('mixed-'+name)/'summary.json'
        if p.exists() and not read(p)['passed']:
            misses.append((p.stat().st_mtime,name))
    if misses:
        name=min(misses)[1]
        queue('027-model-head2','kernel-screen',[name],[K/'group-ready.json',PACKAGES/'bench2/ready.json',S/'conditional-ready.json',OUT/'026-probe-head2.json'])
        # The original coordinator delegates this branch to this sealed fallback. It may have the primary-only task signature in memory.
        # Resume using the corrected, package-specific task signature only after all earlier decisions are available.
        wait(OUT/'026-probe-head2.json')
        while 'exit' not in read(OUT/'026-probe-head2.json'):time.sleep(2)
        time.sleep(4)
        subprocess.run([sys.executable,'-B',str(ROOT/'control/qualify_ranges.py')],check=True)
        break
    time.sleep(4)
