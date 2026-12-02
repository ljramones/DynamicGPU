import hashlib,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
base=ROOT.parent
previous=json.loads((base/'ready.json').read_text())
# Verify every tested graph/shader/source member before reusing its classes.
for p,h in previous['inputs'].items(): assert sha(Path(p))==h,p
cp=[str(base/'classes'),*previous['cp']]
subprocess.run(['javac','--release','25','-g','-cp',os.pathsep.join(cp),'-d',str(ROOT/'classes'),str(ROOT/'src/FourFacts.java')],check=True)
frozen=[ROOT/'protocol.md',ROOT/'src/FourFacts.java',ROOT/'src/EncodeText.java',ROOT/'fixture.py',ROOT/'prepare.py',ROOT/'run.py',
        ROOT/'fixture/fixture.json',*sorted((ROOT/'fixture').glob('*.csv')),*sorted((ROOT/'classes').rglob('*.class')),
        base/'ready.json',Path('/private/tmp/step22-pinned/score'),Path('/private/tmp/step22-shared/cascade.metal')]
(ROOT/'ready.json').write_text(json.dumps({'inputs':{str(p):sha(p) for p in frozen},'cp':cp},indent=2)+'\n')
