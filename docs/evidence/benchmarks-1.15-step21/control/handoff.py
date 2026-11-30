"""Hand the initial GPU job's queued successors to the continuously locked controller."""
import time,shutil
from campaign import ROOT,OUT,QUEUE,read
end=OUT/'010-4k-exact.json'
while not ((ROOT/'results/campaign-lock.json').exists() and end.exists() and 'exit' in read(end)):
    time.sleep(1)
# The first launcher sees only its completed job and the completion marker.
time.sleep(3)
for p in sorted((ROOT/'pending').glob('*.json')):
    p.rename(QUEUE/p.name)
print('Continuous-lease stages enabled',flush=True)
