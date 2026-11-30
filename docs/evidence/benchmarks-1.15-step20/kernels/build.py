from pathlib import Path
import json,subprocess,sys,hashlib,zipfile
r=Path(__file__).resolve().parent; d=r/'package'; repo=r/'candidate'; rel=Path('dynamis-gpu-primitives/src'); pkg=Path('org/dynamisengine/gpu/primitives')
control=Path('/private/tmp/step19-kernels/rc');v2=json.loads((control/'arms.json').read_text());v2hash=json.loads((control/'artifacts.json').read_text());cp=v2['exact']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(cmd,log):
    proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (d/log).write_text(proc.stdout);print(proc.stdout,flush=True);return proc.returncode
def write(f,o):(d/f).write_text(json.dumps(o,indent=2)+'\n')
for dep in cp:assert sha(dep)==v2hash[dep]
classes=d/'classes';clsTest=d/'tests';classes.mkdir(exist_ok=True);clsTest.mkdir(exist_ok=True)
java=pkg/'AttentionF16.java';test=pkg/'DecodePipelineFallbackTest.java';flags=['javac','-g','--release','25']
assert run(flags+['-cp',':'.join(cp),'-d',str(classes),str(repo/rel/'main/java'/java)],'production-compile.log')==0
updated=cp.copy();jr=d/'dynamis-gpu-primitives-step20-exact.jar'
different=[]
with zipfile.ZipFile(cp[3]) as old, zipfile.ZipFile(jr,'w') as new:
    for inf in old.infolist():
        n=inf.filename;b=old.read(inf);p=classes/n
        if p.is_file():
            bt=p.read_bytes()
            if bt!=b:different.append(n);b=bt
        new.writestr(inf,b)
assert all(n.startswith(str(pkg/'AttentionF16')) and n.endswith('.class') for n in different) and different
with zipfile.ZipFile(cp[3]) as old,zipfile.ZipFile(jr) as new:
    assert new.testzip() is None and set(new.namelist())==set(old.namelist())
    assert all(old.read(n)==new.read(n) for n in old.namelist() if n not in different)
jr.chmod(0o444);updated[3]=str(jr)
refs=Path('/private/tmp/step18-joint/m2')
deps=sum((list((refs/i).rglob('*.jar')) for i in ['org/junit/jupiter/junit-jupiter-api','org/junit/platform/junit-platform-commons','org/apiguardian','org/opentest4j']),[])
extra=[str(clsTest),*[str(n) for n in deps if '-javadoc' not in n.name and '-sources' not in n.name]]
assert run(flags+['-cp',':'.join(updated+extra),'-d',str(clsTest),str(repo/rel/'test/java'/test),str(d/'RouteMain.java'),str(d/'Step19AbiSmoke.java')],'test-compile.log')==0
klass='org.dynamisengine.gpu.primitives.'
# Verify that the expanded public range test fails on the old restricted selector.
reason=run(['java','-cp',':'.join(cp+extra),klass+'RouteMain'],'step19-negative-control.log')
assert reason!=0 and 'expected: <attention.decode.exact256> but was: <attention.decode>' in (d/'step19-negative-control.log').read_text()
assert run(['java','-cp',':'.join(updated+extra),klass+'RouteMain'],'selector.log')==0
assert run(['java','-cp',':'.join(updated+extra),klass+'Step19AbiSmoke','true'],'abi.log')==0
write('arms.json',{'stock':cp,'exact':updated})
write('artifacts.json',{p:sha(p) for p in [*cp,*updated]})
rev=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip();base='3cfeabf0cd3150154c2de06ff394d6712ed7c849'
assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no']).strip()
patch=subprocess.check_output(['git','-C',str(repo),'diff','--binary',base,rev]);(d/'exact.patch').write_bytes(patch)
write('provenance.json',{'sources':{'exact':{'repo':str(repo),'revision':rev,'base':base,'patch_sha256':sha(d/'exact.patch')}},'step19_control_primitive_sha256':sha(cp[3]),'step20_primitive_sha256':sha(jr),'step19_entry_changes':different,'shader_manifest_and_resources_byte_identical_to_step19':True,'abi_test':sha(d/'abi.log'),'selector_test':sha(d/'selector.log'),'step19_negative_control':sha(d/'step19-negative-control.log')})
write('ready.json',{'arms_sha256':sha(d/'arms.json'),'artifacts_sha256':sha(d/'artifacts.json'),'provenance_sha256':sha(d/'provenance.json')})
print('Package ready',rev,sha(jr))
