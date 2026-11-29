"""Copy only the confirmed library, documentation and direct tests to a clean isolated product branch."""
import argparse,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('target',type=Path);a=p.parse_args()
target=a.target.resolve();src=a.source.resolve()
def git(*cmd,repo=target,check=True):
    return subprocess.run(['git',*cmd],cwd=repo,text=True,stdout=subprocess.PIPE,check=check)
if git('rev-parse','--short','HEAD').stdout.strip()!='7904b91' or git('status','--porcelain','--untracked-files=no').stdout.strip():raise RuntimeError('unsafe target state')
if git('status','--short','--untracked-files=no',repo=src).stdout.strip():raise RuntimeError('source dirty')
pkg=Path('dynamis-gpu-primitives/src');java=Path('java/org/dynamisengine/gpu/primitives')
docs=Path('docs/primitives.md');mark='### Decode bandwidth (1.8.0)'
stock_docs=(target/docs).read_text();final_docs=(src/docs).read_text()
a1,a2=stock_docs.split(mark,1);b1,b2=final_docs.split(mark,1)
for files,body,msg in [([pkg/'main'/java/'QuantizedGemm.java',pkg/'test'/java/'QuantizedConformance.java',pkg/'test'/java/'QuantizedMatrixTest.java'],a1+mark+b2,'perf(quantized): qualify batch-one M4 Max Q6_K crossovers'),
                       ([pkg/'main'/java/'GemmF16.java',pkg/'test'/java/'GemmF16Test.java'],final_docs,'perf(gemm): use measured M4 Max short-product crossovers')]:
    for rel in files:shutil.copyfile(src/rel,target/rel)
    (target/docs).write_text(body)
    git('add','--',*(str(f) for f in files+[docs]))
    if git('diff','--cached','--quiet',check=False).returncode:
        git('commit','-qm',msg)
for rel in [pkg/'main'/java/'QuantizedGemm.java',pkg/'main'/java/'GemmF16.java',pkg/'test'/java/'QuantizedConformance.java',pkg/'test'/java/'QuantizedMatrixTest.java',pkg/'test'/java/'GemmF16Test.java',docs]:
    if (target/rel).read_bytes()!=(src/rel).read_bytes():raise RuntimeError(str(rel))
print(git('rev-parse','HEAD').stdout.strip())
