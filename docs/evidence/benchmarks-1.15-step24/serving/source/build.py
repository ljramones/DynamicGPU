from pathlib import Path
import subprocess, shutil, json, os, hashlib
R=Path(__file__).resolve().parent
cp=list(json.loads(Path('/private/tmp/step22-four/ready.json').read_text())['cp'])[1:]
src=list((R/'repo/nnjava-gguf-metal/src/main/java').rglob('*.java'))
def call(*a):subprocess.run(a,check=True)
for d in ['classes','harnessclasses','diag','hdiag','results']:(R/d).mkdir(exist_ok=True)
call('javac','--release','25','-cp',os.pathsep.join(cp),'-d',str(R/'classes'),*map(str,src))
subprocess.run(['mvn','-q','-o','-Dmaven.repo.local=/private/tmp/step18-rope/m2','verify'],cwd=R/'repo/nnjava-gguf-metal',check=True)
shutil.copy2(R/'repo/nnjava-gguf-metal/target/nnjava-gguf-metal-0.1.0-SNAPSHOT.jar',R/'nnjava-serving.jar')
call('javac','--release','25','-cp',os.pathsep.join([str(R/'nnjava-serving.jar'),*cp]),'-d',str(R/'harnessclasses'),*map(str,(R/'harness').glob('*.java')))
p=next(p for p in src if p.name=='MetalGraph.java')
s=p.read_text().replace('            unpack.unpackF16','            if (w == layers[0].q) System.err.println("PROJECTION first-query "+m+" FP16");\n            unpack.unpackF16').replace('        (w==head ? headGemm : quant).encode','        if (w == layers[0].q) System.err.println("PROJECTION first-query "+m+" PACKED");\n        (w==head ? headGemm : quant).encode')
(R/'hdiag/MetalGraph.java').write_text(s)
call('javac','--release','25','-cp',os.pathsep.join([str(R/'nnjava-serving.jar'),*cp]),'-d',str(R/'diag'),str(R/'hdiag/MetalGraph.java'))
(R/'cp.json').write_text(json.dumps(cp))
