"""Verify actual Git blobs, all report links, source bytes, submanifests and optional full raw archive."""
import hashlib,json,re,subprocess,sys,zipfile
from pathlib import Path
from archive_utils import digest,verified_zip
from pack import DUR,ARCHIVE,RAW,NAME
def verify(repo,raw=False):
    e=repo/'docs/evidence'/NAME
    report=repo/'docs'/(NAME+'.md')
    def git(*args):return subprocess.check_output(['git','-C',str(repo),*args])
    for row in (e/'SHA256SUMS').read_text().splitlines():
        h,name=row.split('  ',1);p=e/name
        assert digest(p)==h and hashlib.sha256(git('show','HEAD:'+p.relative_to(repo).as_posix())).hexdigest()==h,name
    for p in re.findall(r'\]\(([^)]+)\)',report.read_text()):
        if not p.startswith('http'):assert (report.parent/p.split('#')[0]).exists(),p
    decision=json.loads((e/'runs/selection.json').read_text());code=decision['package']
    rev=json.loads((e/'kernels/packages'/code/'provenance.json').read_text())['sources']['exact']['revision']
    assert not git('diff','--name-only',rev,'HEAD','--','dynamis-gpu-primitives').strip()
    entries=verified_zip(ARCHIVE)
    with zipfile.ZipFile(ARCHIVE) as z:assert z.read(report.name)==report.read_bytes()
    if raw:
        sums=(RAW/'SHA256SUMS').read_text().splitlines()
        for row in sums:
            h,name=row.split('  ',1);assert digest(RAW/name)==h,name
    else:sums=[]
    print(f'Verified Git evidence, {entries} ZIP entries, chosen runtime {rev[:8]}, '+(f'{len(sums)} raw-file digests' if raw else 'and report links.'),flush=True)
if __name__=='__main__':verify(Path(sys.argv[1]),'--raw' in sys.argv[2:])
