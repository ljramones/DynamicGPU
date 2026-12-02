"""Check raw vectors against the compact hash ledger, external frozen references, recorded JARs and aggregate timings."""
from collections import Counter
from pathlib import Path
import json, sys, tempfile,shutil
from model import ROOT,SECOND,FROZEN,STAGES,rows,read,sha,capture_dir,archived
from results import summarize

def verify(stage):
    root=ROOT/'results'/stage
    dirs=list(map(Path,read(root/'accepted-attempts.json')))
    ledger=rows(root/'hashes.csv')
    n=STAGES[stage];resident=stage=='resident32'
    archived_rows=rows(FROZEN/'hashes.csv') if stage!='independent32' else []
    old={(r['engine'],int(r['position'])):r['sha256'] for r in archived_rows if int(r['depth'])==n and int(r['pair'])==1}
    ref=({int(r['position']):r['sha256'] for r in rows(SECOND/'native-vectors.csv')} if stage=='independent32' else {})
    for i,folder in enumerate(dirs,1):
        prov=read(folder/'provenance.json');stat=read(folder/'complete.json')
        assert sha(folder/'provenance.json')==stat['provenance']
        assert all(sha(folder/f)==digest for f,digest in stat['ledgers'].items())
        for r in [x for x in ledger if int(x['fork'])==i]:
            arm=r['arm'];pos=int(r['position']);fname=f'logits-{pos}.f32'
            file=capture_dir(folder,arm,resident)/fname
            assert file.stat().st_size==128256*4 and sha(file)==r['sha256']
            if stage=='independent32' and arm=='native':
                assert r['expected_sha256']==ref[pos]==sha(SECOND/'native'/fname)
            if stage!='independent32' and arm in ('stock','native'):
                assert r['expected_sha256']==old['llama' if arm=='native' else 'nnjava',pos]==sha(archived(n,arm)/fname)
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td)
        for f in root.glob('*.csv'):shutil.copy2(f,temp/f.name)
        assert summarize(temp,stage)==read(root/'summary.json')
    print(stage, len(ledger),'vectors and complete timings independently verified',flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:verify(k)
