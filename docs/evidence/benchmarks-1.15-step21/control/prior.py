"""Preserve the native comparison scores tied to the frozen 32K logits, and the thermal helper."""
import csv,json
from pathlib import Path
from archive_utils import put,digest
def add(e,raw):
    tests=Path('/private/tmp/step20-model/results')
    d=e/'fixtures';d.mkdir(parents=True,exist_ok=True)
    for fixture in ('legacy32','independent32'):
        s=tests/fixture/'agreement.csv'
        with s.open(newline='') as f:
            rows=[v for v in csv.DictReader(f) if v['fork']=='1' and v['arm']=='stock']
        assert len(rows)==513 and all(v['verdict']=='PASS' for v in rows)
        name=fixture+'-step20-native-agreement.csv'
        with (d/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
        (d/(name+'.json')).write_text(json.dumps(dict(source=str(s),source_sha256=digest(s),stock_fork=1,positions=len(rows)),indent=2)+'\n')
    put(Path('/private/tmp/step13-20261128/context/build/thermal'),raw/'packages/thermal')
if __name__=='__main__':
    from pack import EVID,RAW
    add(EVID,RAW)
