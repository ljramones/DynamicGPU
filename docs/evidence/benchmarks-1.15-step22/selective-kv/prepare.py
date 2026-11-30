import subprocess, re
from config import *

def main():
    cp = arms()
    classes = ROOT/'classes'
    pristine = ROOT/'pristine-classes'
    (ROOT/'src').mkdir(exist_ok=True)
    pristine.mkdir(exist_ok=True); classes.mkdir(exist_ok=True)
    base = subprocess.check_output(['git','-C',str(NN),'show',f'2438b75a49ac6c545187199f0326e038a8f01665:{CLASS_SOURCE}']).decode()
    src = ROOT/'src/MetalGraph.java'
    src.write_text(base)
    compile_cmd = ['javac','-g','--release','25','-cp',':'.join(cp)]
    subprocess.run([*compile_cmd,'-d',pristine,src], check=True)
    # Compare compiled executable instructions of the clean class against the shipped binary.
    def instructions(path):
        output=subprocess.check_output(['javap','-classpath', path,'-p','-c','-s',GRAPH], text=True)
        return re.sub(r'#\d+', '#constant',output)
    if instructions(str(pristine)) != instructions(cp[0]): raise ValueError('Stock MetalGraph instruction mismatch')
    point = '            attention.encode(e,qr,cache,i,seq,tokenOutput,shape);'
    assert base.count(point) == 1
    src.write_text(base.replace(point, point+'\n            Trace22.observe(e, i, qr, tokenOutput);'))
    subprocess.run([*compile_cmd,'-d',classes,src,ROOT/'Trace22.java'],check=True)
    pins=[*map(Path,cp),*_tracked(classes),src,ROOT/'Trace22.java',ROOT/'config.py',ROOT/'prepare.py',
          ROOT/'capture.py',ROOT/'fixture.py',ROOT/'protocol.md',PACKAGE/'provenance.json']
    for f in ['legacy32','independent32']:
        pins += [OLD/'fixtures'/f'{f}.csv',OLD/'results'/f/'hashes.csv']
    save(ROOT/'ready.json',dict(pins={str(f):sha(f) for f in pins}, model=MODEL.name, verified_pristine_javap=True,
         nn_source='2438b75a49ac6c545187199f0326e038a8f01665', runtime='102dea77528b16c2d7e69235a6b7fa4507eeec62',
         compile_args=list(map(str,compile_cmd))))
def _tracked(path): return sorted(path.rglob('*.class'))
if __name__=='__main__': main()
