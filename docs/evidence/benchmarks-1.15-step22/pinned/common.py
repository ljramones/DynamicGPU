from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
R = Path(__file__).resolve().parent
FIX = R/'fixtures'
MODEL = Path('/Users/larrymitchell/.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29')
NATIVE=Path('/private/tmp/step20-model/build/native')
THERMAL=Path('/private/tmp/step13-20261128/context/build/thermal')
CASES={'short4':(4096,128),'legacy32':(32768,512),'independent32':(32768,512)}
ROLES={'A':'step10','B':'step21','C':'native'}
ORDERS={'short4':['ABC','BCA','CAB','CBA','BAC','ACB'],
        'legacy32':['CAB','BCA','ABC','ACB','BAC','CBA'],
        'independent32':['CBA','BAC','ACB','ABC','BCA','CAB']}
OPENS={'short4':'CBA','legacy32':'BAC','independent32':'ACB'}
def read(p):return json.loads(Path(p).read_text())
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.new');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');t.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def items(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    p=Path(p);t=p.with_name(p.name+'.new')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
    t.replace(p)
def now():return datetime.now(timezone.utc).isoformat()
def log(*message):print(now(),*message,flush=True)
def lockfd():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    if not os.path.samestat(os.fstat(fd),lock.stat()):raise RuntimeError('Wrong lock')
    return fd
def pins():
    seal=read(R/'ready.json')
    for name,digest in seal['pins'].items():
        if sha(name)!=digest:raise RuntimeError('Changed frozen input '+name)
    return seal
