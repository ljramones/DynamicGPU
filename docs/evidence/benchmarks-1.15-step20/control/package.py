"""Collect Step 20 timing evidence, package sources and numeric ledgers beside a full local raw archive."""
from pathlib import Path
import hashlib,json,os,shutil,tempfile,zipfile
from archive_utils import files,put,digest,make_manifest,verified_zip,copy_raw,clone
R=Path(__file__).resolve().parents[1]
M=Path('/private/tmp/step20-model')
D=Path('/private/tmp/step20-depth')
K=Path('/private/tmp/step20-kernels')
repo=Path('/private/tmp/step20-handoff')
name='benchmarks-1.15-step20'
durable=Path('/Users/larrymitchell/Dynamis/Layer1-Foundation/vectrix/target/DynamisGPU-Step20')
e=repo/'docs/evidence'/name
raw=durable/'raw'
formats={'.py','.cpp','.java','.m','.mm','.inc','.h','.sh','.json','.md','.csv','.txt','.patch','.sha256'}
def read(path):
    return json.loads(path.read_text())
def folder(source,dest,tilt=None):
    for f in files(source):
        rel=f.relative_to(source)
        if (f.suffix in formats or f.name=='SHA256SUMS') and (tilt is None or tilt(f,rel)):put(f,e/dest/rel)
def roots(source,dest):
    for p in source.iterdir():
        if p.is_file() and p.suffix in formats:put(p,e/dest/p.name)
def manifest(base):
    (base/'SHA256SUMS').write_text(make_manifest(base))
def case_results(source,dest):
    for f in files(source):
        rel=f.relative_to(source)
        # All raw attempts are archived separately. Retain each ledger once in the review.
        if f.suffix not in formats:continue
        in_attempt=any(k.startswith('attempt-') for k in rel.parts)
        if in_attempt and f.suffix=='.csv' and f.name not in ['origins.csv','routes.csv']:
            if (source/rel.parts[0]/f.name).exists():continue
        put(f,e/dest/rel)
def keep_binary(p,dst):
    if not dst.exists():clone(p,dst)
    assert digest(p)==digest(dst),p
def build():
    selection=read(R/'results/selection.json')
    assert all(x==0 for x in [x['exit'] for x in read(R/'results/resolved-stages.json').values()])
    for a in [*['legacy32','independent32','seam24']]:
        assert (R/'results'/('routes-'+a)/'summary.json').is_file()
    raw.mkdir(exist_ok=True,parents=True);e.mkdir(exist_ok=True,parents=True)
    (e/'.gitattributes').write_text('* -text\n')
    roots(R,'control');folder(R/'control','control');folder(R/'dispatch','dispatch');folder(R/'results','runs')
    roots(M,'model');folder(M/'support','model/support');folder(M/'fixtures','model/fixtures');folder(M/'build','model/build')
    roots(K,'kernels');folder(K/'package','kernels/package')
    for subset in ('only24','only32'):
        sub=K/'subsets'/subset
        if sub.is_dir():
            roots(sub,'kernels/subsets/'+subset)
            folder(sub/'package','kernels/subsets/'+subset+'/package')
    case_results(M/'results','model/results')
    if (M/'confirmations').is_dir():case_results(M/'confirmations','model/confirmations')
    if (M/'page-confirmations').is_dir():case_results(M/'page-confirmations','model/page-confirmations')
    for z in ('results','confirmations','page-confirmations'):
        if (M/z).is_dir():copy_raw(M/z,raw/'model'/z)
    copy_raw(D/'results',raw/'depth')
    copy_raw(R/'results',raw/'runs')
    copy_raw(K/'results',raw/'kernels')
    folder(K/'results','kernels/results')
    # The depth component carries the native/Java counter sources and all diagnostic strata.
    verified_zip(D/'step20-depth-review.zip',e/'depth')
    for location,tag in [(K,'combined'),(K/'subsets/only24','only24'),(K/'subsets/only32','only32')]:
        if not (location/'qualification/exact/conformance').exists():continue
        src=location/'qualification/exact'
        copy_raw(src/'conformance',raw/'conformance'/tag)
        folder(src/'conformance','conformance/'+tag,lambda f,p:f.suffix=='.json')
        for f in (src/'profile-exits.json',src/'qualify.py',src/'all-profiles.py'):put(f,e/'conformance'/tag/f.name)
    put(Path('/private/tmp/step19-fixture/excerpt-LICENSE.txt'),e/'model/fixtures/source-license.txt')
    put(Path('/private/tmp/step19-fixture/input-excerpt.txt'),raw/'fixtures/sherlock.txt')
    put(Path('/private/tmp/step19-fixture/frozen.json'),e/'model/fixtures/prior-independent.json')
    put(Path('/private/tmp/nnjava-step14-4k/repo/benchmarks/step13-context/fixtures/source.json'),e/'model/fixtures/prior-original.json')
    for s in ['legacy32','independent32','control4']:
        put(Path('/private/tmp/step19-model/results')/s/'hashes.csv',e/'prior'/s/'step19-hashes.csv')
    for tag,pkg in [('combined',K/'package'),('only24',K/'subsets/only24/package'),('only32',K/'subsets/only32/package')]:
        if pkg.is_dir():
            for j in read(pkg/'artifacts.json'):
                f=Path(j)
                if f.suffix=='.jar':keep_binary(f,raw/'packages'/tag/f.name)
    keep_binary(M/'build/native',raw/'packages/reference/native')
    keep_binary(R/'dispatch/libstep20observe.dylib',raw/'packages/reference/libstep20observe.dylib')
    keep_binary(Path('/private/tmp/step13-20261128/context/build/thermal'),raw/'packages/reference/thermal')
    opt=read(R/'results/optional-index.json')
    page=Path('/private/tmp/step20-page')
    if opt['screened'] or ((page/'result.json').is_file() and read(page/'result.json')['status']=='skipped-confirmation'):
        verified_zip(page/'Step20-page-screen.zip',e/'page-index')
        if (page/'results').is_dir():copy_raw(page/'results',raw/'page-index')
    manifest(raw);manifest(e)
    report=repo/'docs'/(name+'.md')
    assert report.is_file()
    put(report,durable/report.name)
    archive=durable/'DynamisGPU-Step20-review.zip'
    with tempfile.TemporaryDirectory(dir=durable) as t:
        zfile=Path(t)/archive.name
        inventory=[]
        with zipfile.ZipFile(zfile,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
            for f,n in [(report,report.name),*((f,'evidence/'+name+'/'+str(f.relative_to(e))) for f in files(e))]:
                z.write(f,n);inventory.append((n,digest(f)))
            z.writestr('SHA256SUMS',''.join(f'{h}  {n}\n' for n,h in sorted(inventory)))
        members=verified_zip(zfile);os.replace(zfile,archive)
    (durable/(archive.name+'.sha256')).write_text(digest(archive)+'  '+archive.name+'\n')
    print(json.dumps(dict(zip=str(archive),members=members,bytes=archive.stat().st_size,sha256=digest(archive),
                         raw=str(raw),raw_manifest=digest(raw/'SHA256SUMS'),evidence=str(e)),indent=2))
if __name__=='__main__':build()
