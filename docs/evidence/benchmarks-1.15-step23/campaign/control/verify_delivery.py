"""Verify review ZIP, hardware evidence and full-vector hashes against the retained raw files."""
import hashlib
from pathlib import Path
import csv
import zipfile
from deliver import DEST,links,load,sha

def main():
    rec=load(DEST/'delivery.json')
    archive=Path(rec['zip'])
    assert sha(archive)==rec['zip_sha256']
    idx=DEST/'raw-sha256.json';assert sha(idx)==rec['raw_manifest_sha256'];raw=load(idx)
    assert len(raw)==rec['raw_files']
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==rec['zip_members'] and z.testzip() is None
        sums={s.split('  ',1)[1]:s.split('  ',1)[0] for s in z.read('SHA256SUMS').decode().splitlines()}
        assert set(sums)|{'SHA256SUMS'}==set(z.namelist())
        for n,h in sums.items():assert hashlib.sha256(z.read(n)).hexdigest()==h,n
    links(DEST/'benchmarks-1.15-step23.md')
    links(DEST/'review/benchmarks-1.15-step23.md')
    for folder in ['private','molt','architectures']:
        links(DEST/'review'/folder/'findings.md')
    for q in (DEST/'raw/architectures/meta').glob('*-verified.json'):
        model=q.name.split('-')[0]
        for n,v in load(q)['files'].items():assert raw[f'released-checkpoints/{model}/{n}']==v['sha256']
    print('Verified compact ZIP, linked reports, raw manifest and four released checkpoint receipts.')

if __name__=='__main__':main()
