"""Release the hardware lock after the nine successful stages and publish checked evidence."""
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path('/private/tmp/step22')
SCOPE={('pinned',('short4',)),('pinned',('legacy32',)),('pinned',('independent32',)),('capture',('legacy32',)),
       ('capture',('independent32',)),('capture',('retrieval32',)),('shared',()),('shared',('four-model',)),('shared',('facts-model',))}
def read(p):return json.loads(p.read_text())
def main():
    while True:
        good=set()
        for p in (ROOT/'stages').glob('*.json'):
            rec=read(p)
            if rec.get('exit')==0:
                job=read(ROOT/'jobs'/p.name)
                good.add((job['kind'],tuple(job['args'])))
        if SCOPE<=good:break
        time.sleep(3)
    (ROOT/'finish').touch()
    while not read(ROOT/'lock.json').get('released'):time.sleep(2)
    print('GPU research run finished; lock released',flush=True)
    while not all(p.exists() for p in (Path('/private/tmp/step22-capture/packet.json'),Path('/private/tmp/step22-pinned/packet.json'),
                                      Path('/private/tmp/step22-four/fact-test/Step22-four-facts-review.zip'),
                                      Path('/private/tmp/step22-four/fact-test/findings.md'))):time.sleep(3)
    for task in ['report.py','deliver.py','handoff.py']:
        print(task,flush=True)
        subprocess.run([sys.executable,'-B',str(ROOT/'control'/task)],check=True)
    print('Verified report, raw evidence and compact ZIP',flush=True)
if __name__=='__main__':main()
