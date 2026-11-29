"""Build public production sources, the packaged native reference, and a separate diagnostic redefinition."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
DEFAULT_GPU=Path('/private/tmp/dynamisgpu-step12-qualified-final')
LIBS=Path('/Users/larrymitchell/Dynamis/Layer1-Foundation/vectrix/target/DynamisGPU-Step12-20261127/public-runtime/lib')
SOURCE=Path('nnjava-gguf-metal/src/main/java')
PACKAGE=Path('org/dynamisengine/nn/inference/llama31metal')

def sh(args,**opts):
    return subprocess.run(list(map(str,args)),check=True,**opts)
def tree(root):
    result=sha256()
    for file in sorted(x for x in root.rglob('*') if x.is_file()):
        result.update(str(file.relative_to(root)).encode()+b'\0'+sha256(file.read_bytes()).digest())
    return result.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',required=True,type=Path);p.add_argument('--gpu',type=Path,default=DEFAULT_GPU)
    p.add_argument('--libs',type=Path,default=LIBS)
    a=p.parse_args(); out=a.build.resolve();out.mkdir(parents=True)
    roots=[]
    for module in ('api','metal','primitives'):
        dest=out/('gpu-'+module)
        shutil.copytree(a.gpu/f'dynamis-gpu-{module}/target/classes',dest)
        roots.append(dest)
    if not (out/'gpu-metal/native/macos-arm64/libdynamis_metal.dylib').is_file():
        raise ValueError('Missing integrated native Metal bridge')
    for jar in ('vectrix-ml-4.0.0.jar','vectrix-core-4.0.0.jar'):
        dest=out/jar;shutil.copy2(a.libs/jar,dest);roots.append(dest)
    runtime=':'.join(map(str,roots))
    gate=out/'production';gate.mkdir()
    sh(['javac','--release','25','-cp',runtime,'-d',gate,*sorted((REPO/SOURCE).rglob('*.java'))])
    publicjar=out/'nnjava-gguf-metal.jar'
    sh(['jar','cf',publicjar,'-C',gate,'.'])
    prodcp=str(publicjar)+':'+runtime
    classes=out/'probe';classes.mkdir()
    sh(['javac','--release','25','-cp',prodcp,'-d',classes,HERE/'ContextTrace.java',HERE/'ContextClient.java'])
    (out/'MANIFEST.MF').write_text('Manifest-Version: 1.0\nPremain-Class: org.dynamisengine.nn.inference.llama31metal.ContextTrace\nCan-Redefine-Classes: true\n\n')
    sh(['jar','cfm',out/'agent.jar',out/'MANIFEST.MF','-C',classes,str(PACKAGE/'ContextTrace.class')])
    graph=(REPO/SOURCE/PACKAGE/'MetalGraph.java').read_text()
    marker='''try (var e = device.encoder()) {
            try (var dst = x0.slice'''
    injection='''try (var e = device.encoder()) {
            ContextTrace.encode(e);
            try (var dst = x0.slice'''
    marker2='''await(submission);
                for (int j=0; j<reads.length; j++)'''
    insertion2='''await(submission);
                ContextTrace.completed(submission);
                for (int j=0; j<reads.length; j++)'''
    if graph.count(marker)!=1 or graph.count(marker2)!=1: raise ValueError('MetalGraph changed since hook review')
    shadow=out/'diagnostic-source/MetalGraph.java';shadow.parent.mkdir()
    shadow.write_text(graph.replace(marker,injection).replace(marker2,insertion2))
    diag=out/'diagnostic';diag.mkdir()
    sh(['javac','--release','25','-cp',str(classes)+':'+prodcp,'-d',diag,shadow])
    sh(['clang++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-I/opt/homebrew/include','-L/opt/homebrew/lib',
        '-Wl,-rpath,/opt/homebrew/lib',HERE/'capture.cpp','-lllama','-lggml','-lggml-base','-o',out/'native'])
    sh(['clang','-framework','Foundation',HERE/'thermal.m','-o',out/'thermal'])
    source_tree=subprocess.check_output(['git','rev-parse','HEAD:nnjava-gguf-metal/src/main/java'],cwd=REPO,text=True).strip()
    manifest=dict(cp=str(classes)+':'+prodcp,diagnostic=str(diag/PACKAGE/'MetalGraph.class'),
                  runtime={p.name:tree(p) if p.is_dir() else sha256(p.read_bytes()).hexdigest() for p in roots},
                  native_sha256=sha256((out/'native').read_bytes()).hexdigest(),
                  source_tree=source_tree,repository_main='559b2bfa84f354c9bc6b46ad54bad428f11d7e4b',
                  primitive_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.gpu,text=True).strip(),
                  instrumented_sha256=sha256((diag/PACKAGE/'MetalGraph.class').read_bytes()).hexdigest(),
                  java=subprocess.check_output(['java','--version'],text=True).strip(),
                  public_sha256=sha256(publicjar.read_bytes()).hexdigest())
    (out/'build.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
