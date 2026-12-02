from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile
ROOT = Path(__file__).resolve().parent
def read(path):
    return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2)+'\n')
def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))
def save(path, data):
    assert data
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f, data[0].keys())
        writer.writeheader();writer.writerows(data)
def packages():
    pin=read(ROOT/'package/ready.json')
    for file,key in [('arms.json','arms_sha256'),('artifacts.json','artifacts_sha256'),('provenance.json','provenance_sha256')]:
        assert sha(ROOT/'package'/file)==pin[key],file
    for file,digest in read(ROOT/'package/artifacts.json').items():
        assert sha(file)==digest,file
    return read(ROOT/'package/arms.json')
def lockfd():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    return fd
def check_tools():
    for file,h in read(ROOT/'probe-ready.json')['input_sha256'].items():
        assert sha(file)==h, file
def attempt(stage):
    folder=ROOT/'results'/stage
    folder.mkdir(parents=True,exist_ok=True)
    n=max((int(p.name.split('-')[1]) for p in folder.glob('attempt-*')),default=0)+1
    out=folder/f'attempt-{n}';out.mkdir()
    return out
def java(cp, directory, seed, layout, arm, mode):
    return ['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',':'.join([str(ROOT/'classes'),*cp]),
        'org.dynamisengine.gpu.primitives.Step20Probe',str(directory),str(seed),layout,arm,mode]
