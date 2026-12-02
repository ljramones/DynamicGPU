from pathlib import Path
import csv, hashlib, json, os, tempfile

ROOT = Path(__file__).resolve().parent
PACKAGE = Path('/private/tmp/step21-kernels/packages/both')
MODEL = Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
NN = Path('/private/tmp/step18-rope/nn')
CLASS_SOURCE = Path('nnjava-gguf-metal/src/main/java/org/dynamisengine/nn/inference/llama31metal/MetalGraph.java')
OLD = Path('/private/tmp/step20-model')
DEPTH = 32768
LAST = {'legacy32':128, 'independent32':128, 'retrieval32':2}
OBS = 'org.dynamisengine.nn.inference.llama31metal.Trace22'
GRAPH = 'org.dynamisengine.nn.inference.llama31metal.MetalGraph'

def read(p): return json.loads(Path(p).read_text())
def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix('.part')
    t.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    t.replace(p)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f))
def write_rows(p, rows):
    rows = list(rows)
    with Path(p).open('w',newline='') as f:
        writer=csv.DictWriter(f, rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
def lock_ok():
    fd = int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock = Path(tempfile.gettempdir()) / f'dynamisgpu-step5-{os.getuid()}.lock'
    if not os.path.samestat(os.fstat(fd), lock.stat()): raise RuntimeError('GPU lock not held')
def arms():
    cp = read(PACKAGE/'arms.json')['exact']
    assert all(sha(j) == read(PACKAGE/'artifacts.json')[j] for j in cp)
    assert sha(cp[3]) == '6c914846fbc8859531cbe30902a0cf64570284b08dc85cb824ef34cae42af8fc'
    return cp
