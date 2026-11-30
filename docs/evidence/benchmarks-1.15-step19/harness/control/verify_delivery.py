"""Verify the bundled report, all committed evidence, and the tested runtime tree after local integration."""
import hashlib
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.parse import unquote
repo=Path(sys.argv[1]).resolve()
durable=Path('/Users/larrymitchell/Dynamis/Layer1-Foundation/vectrix/target/DynamisGPU-Step19')
report=repo/'docs/benchmarks-1.15-step19.md'
evidence=repo/'docs/evidence/benchmarks-1.15-step19'
def sha(data):return hashlib.sha256(data).hexdigest()
def output(*args): return subprocess.check_output(args,cwd=repo)
lines=(evidence/'SHA256SUMS').read_text().splitlines()
for line in lines:
    digest,name=line.split('  ',1)
    path=evidence/name
    assert sha(path.read_bytes())==digest and sha(output('git','show','HEAD:'+str(path.relative_to(repo))))==digest,name
for link in re.findall(r'\]\(([^)]*)\)',report.read_text()):
    if not link.startswith('http'):
        assert (report.parent/unquote(link.split('#')[0])).exists(),link
archive=durable/'DynamisGPU-Step19-review.zip'
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert z.read(report.name)==report.read_bytes()
    for line in z.read('SHA256SUMS').decode().splitlines():
        h,n=line.split('  ',1);assert sha(z.read(n))==h,n
count=len(lines)
assert output('git','diff','fcc9bd60','HEAD','--','dynamis-gpu-primitives').strip()==b''
print('Verified',count,'Git evidence files, report links, ZIP, production sources and shaders.')
