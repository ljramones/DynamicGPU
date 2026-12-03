"""Pin package, inputs, executables and protocol after CPU origin verification."""
from run import *
from itertools import permutations
for s in SCOPES:
    sched=schedule(s,1)+schedule(s,2)
    for a,b in permutations(NAMES.values(),2):assert sum(o.index(a)<o.index(b) for o in sched)==4
    assert all([sum(o.index(a)==slot for o in sched) for slot in range(3)]==[3,2,3] for a in ('stock','exact'))
cp=read(K/'arms.json');assert set(cp)=={'stock','exact'} and len(cp['stock'])==len(cp['exact'])==6
assert sha(cp['stock'][3])=='bf6cf8397cb35eedf747266f567589ad1b7b1d9013d36c343ffd3eaabde80ab1'
assert sha(cp['exact'][3])=='e6dcdd0389005654171d3d92fce9e74f712a920c2bd93104655d6c2618293939'
for a in cp:
    for i,f in enumerate(cp[a]):
        assert sha(f)==read(K/'artifacts.json')[f]
        if i!=3:assert f==cp['stock'][i]
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);subprocess.run(['java','-cp',':'.join([str(R/'classes'),*cp[a]]),'Resident20','origins',d],check=True)
        verify_origins(d,cp[a])
hist=Path('/private/tmp/nnjava-step14-4k/repo/benchmarks/step13-context/fixtures/source.json')
oracle=read(hist);lib=Path('/opt/homebrew/opt/llama.cpp/lib/libllama.dylib');metal=Path('/opt/homebrew/opt/ggml/libexec/libggml-metal.so')
assert sha(lib)==oracle['libllama.dylib_sha256'] and sha(metal)==oracle['libggml-metal.so_sha256']
assert sha(MODEL)==oracle['checkpoint_sha256']
files=[R/f for f in ['protocol.md','run.py','summarize.py','Resident20.java','classes/Resident20.class','build/native','build/native.cpp','build/build.json','prepare.py','support/score.py','support/step13_reference.py','fixtures/fixtures.json']]
files.extend(F/(s+'.csv') for s in SCOPES);files.extend(S19/s/'hashes.csv' for s in SCOPES[:2])
files.extend([MODEL,lib,metal,K/'arms.json',K/'artifacts.json',K/'provenance.json',K/'ready.json',hist])
obj=dict(created=now(),pins={str(p):sha(p) for p in files},schedules={s:[schedule(s,1),schedule(s,2)] for s in SCOPES},model=oracle['checkpoint_sha256'],parent_needed='serialized hardware lock; separate actual-dispatch diagnostics')
dump(R/'ready.json',obj);print('Step20 ordinary model preflight OK',sha(R/'ready.json'))
