"""Create sealed Step 21 candidate packages from e07420a8's deployed runtime classpath."""
from pathlib import Path
import json, subprocess, shutil, sys, hashlib, zipfile
ROOT = Path(__file__).resolve().parent
CANON = Path('/Users/larrymitchell/Dynamis/Layer2-Geometry-Animation/DynamisGPU')
PRIOR = Path('/private/tmp/step20-kernels/subsets/only24/package')
BASE = '69c0a61ded533ebe3d80fb4ecbe96d25d00846c4'
NS = 'org/dynamisengine/gpu/primitives/'
PKG = 'org.dynamisengine.gpu.primitives.'
def read(p): return json.loads(Path(p).read_text())
def write(p,v): Path(p).write_text(json.dumps(v,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(repo,*args):return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
def cmd(argv,log,negative=False):
    with log.open('w') as out:p=subprocess.run(argv,stdout=out,stderr=subprocess.STDOUT)
    if bool(p.returncode)!=negative:raise RuntimeError(str(log)+'\n'+log.read_text()[-2000:])
def make(kind):
    repo=ROOT/'source'/kind; pkg=ROOT/'packages'/kind
    if (pkg/'ready.json').is_file():return
    pkg.mkdir(exist_ok=True); cp=read(PRIOR/'arms.json')['exact']
    for f in cp:assert sha(f)==read(PRIOR/'artifacts.json')[f]
    assert sha(cp[3])=='7504a420daef9a73166d67cf60dbc2b936f023a6a57a0699a08e7112236713d5'
    if not repo.is_dir():
        subprocess.run(['git','clone','-q','--shared',str(CANON),str(repo)],check=True)
        git(repo,'switch','-q','-c','perf/step21-'+kind,BASE)
    bounded4=kind in ['only4','both','bench','bench2'];upper=kind in ['only32','both','bench','bench2','twoBoth']
    two=kind in ['two4','twoBoth','bench2'];bench=kind.startswith('bench')
    basepath=repo/'dynamis-gpu-primitives/src';java=basepath/('main/java/'+NS+'AttentionF16.java')
    test=basepath/('test/java/'+NS+'DecodePipelineFallbackTest.java')
    if git(repo,'rev-parse','HEAD')==BASE:
        text=java.read_text()
        if bench:
            member='    private boolean longPagedDecode(Shape s, int pageSize, GpuBuffer lengths) {'
            control="""    // Benchmark-only routing. The trial controller changes this once per response.
    private static final ThreadLocal<Integer> STEP21_ROUTE = ThreadLocal.withInitial(() -> 0);

    public static void step21Route(int route) {
        if (route < 0 || route > MAX_TRIAL_ROUTE) throw new IllegalArgumentException("Unrecognized trial route");
        STEP21_ROUTE.set(route);
    }

"""
            text=text.replace(member,control.replace('MAX_TRIAL_ROUTE','4' if two else '3')+member)
        length='((s.keys() >= 24_575 && s.keys() <= 24_702) || (s.keys() >= 32_769 && s.keys() <= 32_896))'
        assert text.count(length)==1
        parts=[]
        if bounded4 or two:
            flag='((STEP21_ROUTE.get() & 1) != 0)' if bench else None
            if two and bench:flag='('+flag+' || STEP21_ROUTE.get() == 4)'
            predicate='s.keys() >= 4_097 && s.keys() <= 4_224'
            parts.append('('+((flag+' && ') if flag else '')+predicate+')')
        parts.append('(s.keys() >= 24_575 && s.keys() <= 24_702)')
        if upper and not bench:
            parts.append('(s.keys() >= 32_769 && s.keys() <= 33_280)')
        else:
            parts.append('(s.keys() >= 32_769 && s.keys() <= 32_896)')
            if upper:parts.append('((STEP21_ROUTE.get() & 2) != 0 && s.keys() >= 32_897 && s.keys() <= 33_280)')
        text=text.replace(length,'('+'\n                    || '.join(parts)+')')
        java.write_text(text)
        t=test.read_text()
        old='24_574, 24_703, 32_768, 32_897, 33_024, 33_025, 33_280, 33_281'
        new='24_575, 24_576, 24_577, 24_702, 32_769, 32_896'
        ordinary=[4096,4225,24574,24703,32768,33281];exact=[24575,24576,24577,24702,32769,32896]
        (exact if bounded4 or two else ordinary).extend([4097,4160,4224])
        (exact if upper else ordinary).extend([32897,33024,33025,33280])
        assert t.count(old)==t.count(new)==1
        t=t.replace('Math.ceilDiv(keys, 256)', 'Math.ceilDiv(keys, keys <= 4_096 ? 128 : 256)')
        test.write_text(t.replace(old,', '.join(f'{i:_}' for i in sorted(ordinary))).replace(new,', '.join(f'{i:_}' for i in sorted(exact))))
        if two:
            from head2 import implement
            implement(kind,repo,java,test)
        git(repo,'add','dynamis-gpu-primitives')
        desc={'bench':'test(attention): control measured decode ranges inside one resident JVM','only4':'perf(attention): enable exact decode for the measured 4K interval','only32':'perf(attention): extend exact decode through the 512-call 32K interval','both':'perf(attention): qualify exact 4K and extended 32K decode intervals','two4':'perf(attention): split 4K query heads over two groups','twoBoth':'perf(attention): split 4K query heads and extend exact 32K decode','bench2':'test(attention): isolate query-head workgroups in a resident model'}
        git(repo,'commit','-qm',desc[kind])
    rev=git(repo,'rev-parse','HEAD');assert not git(repo,'status','--porcelain','--untracked-files=no')
    classes=pkg/'classes';tests=pkg/'tests';classes.mkdir(exist_ok=True);tests.mkdir(exist_ok=True)
    flags=['javac','-g','--release','25']
    cmd(flags+['-cp',':'.join(cp),'-d',str(classes),str(java)],pkg/'javac.log')
    basejar=Path(cp[3]); jar=pkg/('dynamis-gpu-primitives-step21-'+kind+'.jar')
    resources=basepath/'main/resources'
    different=[]
    with zipfile.ZipFile(basejar) as old,zipfile.ZipFile(jar,'w') as out:
        for i in old.infolist():
            src=classes/i.filename
            if two and i.filename==NS+'kernels/kernels.properties':src=resources/i.filename
            b=old.read(i);n=src.read_bytes() if src.is_file() else b
            if n!=b:different.append(i.filename)
            out.writestr(i,n)
        if two:
            for suffix in ['spv','metal']:
                name=NS+'kernels/attn_decode_wave_128_head2.'+suffix
                assert name not in old.namelist();out.write(resources/name,name);different.append(name)
    expected=[NS+'AttentionF16.class']
    if two:expected.extend([NS+'kernels/kernels.properties',*[NS+'kernels/attn_decode_wave_128_head2.'+s for s in ['spv','metal']]])
    assert set(expected).issubset(different) and set(different)-set(expected) <= {NS+'AttentionF16$DecodeBatch.class'},different
    with zipfile.ZipFile(jar) as out:assert out.testzip() is None
    tcpp=cp.copy();tcpp[3]=str(jar)
    deps=read('/private/tmp/step20-kernels/testcp.json')
    deps=[d for d in deps if d.endswith('.jar')]
    shutil.copy2(PRIOR/'RouteMain.java',pkg/'RouteMain.java')
    if bench:
        main=pkg/'RouteMain.java';main.write_text(main.read_text().replace('var test =','AttentionF16.step21Route(3);\n        var test ='))
    shutil.copy2(PRIOR/'Step19AbiSmoke.java',pkg/'Step19AbiSmoke.java')
    cmd(flags+['-cp',':'.join(tcpp+deps),'-d',str(tests),str(test),str(pkg/'RouteMain.java'),str(pkg/'Step19AbiSmoke.java')],pkg/'compile-mock.log')
    jcp=['java','-cp',':'.join([str(tests),*tcpp,*deps])]
    cmd(jcp+[PKG+'RouteMain'],pkg/'mock.log')
    cmd(jcp+[PKG+'Step19AbiSmoke','true'],pkg/'abi.log')
    if not bench:
        cmd(['java','-cp',':'.join([str(tests),*cp,*deps]),PKG+'RouteMain'],pkg/'negative.log',True)
        assert 'org.opentest4j.AssertionFailedError' in (pkg/'negative.log').read_text()
    (pkg/'source.patch').write_bytes(subprocess.check_output(['git','-C',str(repo),'diff','--binary',BASE,rev]))
    write(pkg/'arms.json',dict(stock=cp,exact=tcpp))
    write(pkg/'artifacts.json',{f:sha(f) for f in [*cp,*tcpp]})
    write(pkg/'provenance.json',dict(sources={'exact':dict(repo=str(repo),revision=rev,base=BASE)},kind=kind,patch_sha256=sha(pkg/'source.patch'),changed_jar_entries=different,bench_switch=bench))
    write(pkg/'ready.json',{n+'_sha256':sha(pkg/(n+'.json')) for n in ['arms','artifacts','provenance']})
    print('Ready',kind,rev,sha(jar),flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:make(key)
