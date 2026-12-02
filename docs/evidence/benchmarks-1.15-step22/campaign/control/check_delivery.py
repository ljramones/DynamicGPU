import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

D=Path('/Users/larrymitchell/Dynamis/Layer1-Foundation/vectrix/target/DynamisGPU-Step22')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
def links(report):
    for name in re.findall(r'\]\(([^)]+)\)',report.read_text()):
        if '://' not in name and not (report.parent/name).is_file():raise RuntimeError(f'{report}: {name}')
def main():
    rec=load(D/'delivery.json');zpath=Path(rec['archive'])
    assert sha(zpath)==rec['zip_sha256']
    with zipfile.ZipFile(zpath) as z:
        manifest=dict(line.split('  ',1)[::-1] for line in z.read('SHA256SUMS').decode().splitlines())
        assert len(manifest)+1==rec['members'] and set(z.namelist())==set(manifest)|{'SHA256SUMS'}
        for k,h in manifest.items():assert hashlib.sha256(z.read(k)).hexdigest()==h,k
    for report in (Path(rec['report']),D/'review/benchmarks-1.15-step22.md'):links(report)
    assert sha(D/'raw-sha256.json')==rec['raw_sha256']
    raw=load(D/'raw-sha256.json')
    # Also check supplied capture and logit manifests against the retained physical copy.
    for receipt in (D/'raw/selective-kv/results').glob('*/attempt-*/receipt.json'):
        for name,h in load(receipt)['files'].items():
            assert raw[(receipt.parent/name).relative_to(D/'raw').as_posix()]==h,name
    for ledger in (D/'raw/pinned/results').glob('*/attempt-*/hashes.csv'):
        with ledger.open() as f:
            for row in csv.DictReader(f):
                rel=(ledger.parent/row['arm']/('logits-'+row['position']+'.f32')).relative_to(D/'raw').as_posix()
                assert raw[rel]==row['sha256'],rel
    for ledger in (D/'raw/four-requests/results').glob('*/logit-hashes.json'):
        for name,h in load(ledger).items():
            assert raw[(ledger.parent/name).relative_to(D/'raw').as_posix()]==h
    print('Verified compact archive, report links, capture, and model-logit manifests;',len(raw),'raw files.')
if __name__=='__main__':main()
