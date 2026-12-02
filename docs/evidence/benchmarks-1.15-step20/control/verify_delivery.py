"""Check Git evidence, local report links, compact ZIP and the source tree of the selected package."""
import hashlib,json,re,subprocess,sys,zipfile
from pathlib import Path
from archive_utils import digest,verified_zip
repo=Path(sys.argv[1]).resolve()
code='benchmarks-1.15-step20'
e=repo/'docs/evidence'/code
report=repo/'docs'/(code+'.md')
base=Path('/Users/larrymitchell/Dynamis/Layer1-Foundation/vectrix/target/DynamisGPU-Step20')
archive=base/'DynamisGPU-Step20-review.zip'
def cmd(*args):return subprocess.check_output(['git','-C',str(repo),*args])
lines=(e/'SHA256SUMS').read_text().splitlines()
for line in lines:
    sha,name=line.split('  ',1);p=e/name
    assert digest(p)==sha and hashlib.sha256(cmd('show','HEAD:'+p.relative_to(repo).as_posix())).hexdigest()==sha,name
for name in re.findall(r'\]\(([^)]+)\)',report.read_text()):
    if not name.startswith('http'):assert (report.parent/name.split('#')[0]).exists(),name
selection=json.loads((e/'runs/selection.json').read_text())
revision=selection.get('source',{}).get('sources',{}).get('exact',{}).get('revision','3cfeabf')
assert not cmd('diff','--name-only',revision,'HEAD','--','dynamis-gpu-primitives').strip()
members=verified_zip(archive)
with zipfile.ZipFile(archive) as z:assert z.read(report.name)==report.read_bytes()
assert (base/'raw/SHA256SUMS').stat().st_size>0
print('Verified',len(lines),'committed evidence digests,',members,'review files, report links and runtime/shaders at',revision[:8])
