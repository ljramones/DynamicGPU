from pathlib import Path
import subprocess
from common import *
cp=read(BASE/'arms.json')['exact']
subprocess.run(['javac','--release','25','-cp',':'.join(cp),'-d',ROOT/'classes',ROOT/'Short21.java'],check=True)
subprocess.run(['java','-cp',':'.join([str(ROOT/'classes'),*cp]),'Short21','origins',ROOT],check=True)
origins(ROOT,cp)
prior=read('/private/tmp/step20-depth/schedule-pins.json')
refs=[MODEL,NATIVE,Path('/opt/homebrew/opt/llama.cpp/lib/libllama.dylib'),Path('/opt/homebrew/opt/ggml/libexec/libggml-metal.so')]
pin({p:prior[str(p)] for p in refs})
f=Path('/private/tmp/nnjava-step14-4k/repo/benchmarks/step13-context/fixtures')
for depth,scope in [(4096,'control4'),(32768,'legacy32')]:
    assert sha(FIX/f'tokens-{depth}.csv')==prior[str(f/f'tokens-{depth}.csv')]
    assert sha(FIX/f'frozen-{depth}.csv')==prior['/private/tmp/step19-model/results/'+scope+'/hashes.csv']
all_files=refs+[THERMAL,ROOT/'protocol.md',ROOT/'Short21.java',ROOT/'classes/Short21.class',ROOT/'run.py',ROOT/'common.py',ROOT/'analyze.py',ROOT/'seal.py',*sorted((ROOT/'support').glob('*.py')),*sorted(FIX.iterdir())]
seals={str(p):sha(p) for p in all_files}
target=ROOT/'ready.json'
if target.exists():assert read(target)['pins']==seals
else:dump(target,dict(sealed=utc(),pins=seals,default_command=['python3','-B',str(ROOT/'run.py'),'exact4']))
print('ready',target,sha(target))
