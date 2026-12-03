"""Pin the rebuilt replay-safe Step 19 binaries before any full-model timing and verify their load paths on CPU."""
import json
import subprocess
import tempfile
from pathlib import Path
from model import KERNELS, ROOT, dump, read, sha, verified_origins

def validate():
    old=KERNELS.parent
    constants=('arms.json','crossover.json','artifacts.json','flags.json','provenance.json')
    files={str(KERNELS/n):sha(KERNELS/n) for n in constants}
    classes=read(KERNELS/'arms.json'); classes['overlay']=read(KERNELS/'crossover.json')
    oldclasses=read(old/'arms.json'); oldclasses['overlay']=read(old/'crossover.json')
    pins=read(KERNELS/'artifacts.json')
    for a,paths in classes.items():
        for p in paths:
            assert pins[str(Path(p).resolve())]==sha(p),p
        assert len(paths)==6, a
        old_shader=sha(oldclasses[a][3]);new_shader=sha(paths[3]);changed=a in ('overlay','exact')
        assert (old_shader!=new_shader)==changed, f'{a}: unexpected v1-v2 jar difference'
        with tempfile.TemporaryDirectory() as dst:
            subprocess.run(['java','-cp',':'.join([str(ROOT/'classes'),*paths]),'Resident19','origins',dst],check=True)
            verified_origins(Path(dst),paths)
        print(a,new_shader,flush=True)
    package_seal=ROOT/'package-seal.json'
    if package_seal.exists():
        assert read(package_seal)==files, 'Frozen package seal disagrees'
    else:dump(package_seal,files)
    print('Sealed package manifests', package_seal, sha(package_seal))

if __name__=='__main__':validate()
