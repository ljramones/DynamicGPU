"""Compile the ABI/replay regression harness, run its ABI test, or run the Metal replay regression under the shared GPU lock."""
from pathlib import Path
import os, subprocess, json, sys
r=Path(__file__).resolve().parent
stage=sys.argv[1]
art=r/'v2'
qualified=Path('/private/tmp/step18-joint/qualified-source')
refs=Path('/private/tmp/step18-joint/m2')
prev=json.loads((r/'arms.json').read_text())
arms=json.loads((art/'arms.json').read_text()) if (art/'arms.json').exists() else prev
classes=r/'smoke-classes';classes.mkdir(exist_ok=True)
deps=list((refs/'org/junit/jupiter/junit-jupiter-api').rglob('*.jar'))+list((refs/'org/opentest4j').rglob('*.jar'))+list((refs/'org/apiguardian').rglob('*.jar'))+list((refs/'org/junit/platform/junit-platform-commons').rglob('*.jar'))
extras=[str(classes),str(qualified/'dynamis-gpu-primitives/target/test-classes'),*[str(p) for p in deps if '-sources' not in p.name and '-javadoc' not in p.name]]
def cp(arm):return ':'.join(arm+extras)
if stage=='compile':
    args=['javac','-g','--release','25','-cp',cp(arms['exact']),'-d',str(classes),str(r/'replay-exact/dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/MetalAttentionTest.java'),str(r/'Step19ReplayMain.java'),str(r/'Step19AbiSmoke.java')]
    subprocess.run(args,check=True)
elif stage=='abi':
    overlay=json.loads((art/'crossover.json').read_text())
    for name,arm in {**arms,'crossover':overlay}.items():
        subprocess.run(['java','-cp',cp(arm),'org.dynamisengine.gpu.primitives.Step19AbiSmoke',str(name in ('exact','crossover')).lower()],check=True)
elif stage=='replay':
    import tempfile,hashlib
    pin=json.loads((art/'artifacts.json').read_text());arm=arms['exact']
    for a in arm:assert hashlib.sha256(Path(a).read_bytes()).hexdigest()==pin[a]
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    subprocess.run(['java','--enable-native-access=ALL-UNNAMED','-cp',cp(arm),'org.dynamisengine.gpu.primitives.Step19ReplayMain'],check=True,pass_fds=(fd,))
else:sys.exit('specify compile, abi or replay')
