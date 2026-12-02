"""Collect immutable Step 21 ledgers and raw local artifacts, and build the verified small review ZIP."""
import csv
import hashlib
import json
import os
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from archive_utils import copy_raw,digest,files,make_manifest,put,verified_zip
from results_report import R,H,K,S,L,NAME

DUR=Path('/Users/larrymitchell/Dynamis/Layer1-Foundation/vectrix/target/DynamisGPU-Step21')
RAW=DUR/'raw'
EVID=H/'docs/evidence'/NAME
ARCHIVE=DUR/'DynamisGPU-Step21-review.zip'
def get(p):return json.loads(p.read_text())
def save(p,o):
    p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(o,indent=2)+'\n')
def compact(src,dst,allowed):
    for p in files(src):
        if p.suffix in allowed:put(p,dst/p.relative_to(src))
def timeline():
    receipt=get(R/'results/campaign-lock.json')
    assert receipt.get('released'),receipt
    jobs=[]
    for p in (R/'results/execution').glob('*.json'):
        j=get(p);assert 'exit' in j and digest(p.with_suffix('.log'))==j['log_sha256']
        assert j['shared_lock']==receipt['shared_lock']
        jobs.append(j)
    jobs.sort(key=lambda v:v['start'])
    def t(d):return datetime.fromisoformat(d)
    assert all(t(a['end'])<=t(b['start']) for a,b in zip(jobs,jobs[1:]))
    assert all(t(q['end'])>=t(q['start']) for q in jobs)
    assert jobs[0]['stage']=='010-4k-exact' and t(jobs[0]['end'])<=t(receipt['acquired'])
    assert all(t(q['start'])>=t(receipt['acquired']) and t(q['end'])<=t(receipt['released']) for q in jobs[1:])
    with (R/'results/job-timeline.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['stage','start_utc','end_utc','seconds','exit','shared_lock','sha256'])
        for q in jobs:w.writerow([q['stage'],q['start'],q['end'],f"{(t(q['end'])-t(q['start'])).total_seconds():.3f}",q['exit'],q['shared_lock'],q['log_sha256']])
    return jobs
def unpack(z,out):
    if out.exists():
        # Allow restart after an interrupted raw-file archive. Verify any previously extracted component before reuse.
        with zipfile.ZipFile(z) as a:
            assert (out/'SHA256SUMS').read_bytes()==a.read('SHA256SUMS')
            for r in (out/'SHA256SUMS').read_text().splitlines():
                h,n=r.split('  ',1);assert digest(out/n)==h,n
        return verified_zip(z)
    return verified_zip(z,out)
def package():
    selection=get(R/'results/selection.json');pkg=selection['package']
    from prior import add
    add(EVID,RAW)
    timeline();EVID.mkdir(parents=True,exist_ok=True);DUR.mkdir(parents=True,exist_ok=True)
    (EVID/'.gitattributes').write_text('* -text\n')
    sources=[(S/'Step21-4K-model.zip','short'),(L/'Step21-long-review.zip','long'),(K/'step21-kernels-review.zip','kernels')]
    sums={}
    for path,tag in sources:
        sums[tag]=dict(zip=path.name,sha256=digest(path),files=unpack(path,EVID/tag))
    # Do not accept stale component packets.
    for src,rel in [(K/'qualification'/pkg/'verified.json',Path('kernels/qualification')/pkg/'verified.json'),
                    (L/'verification.json',Path('long/verification.json'))]:
        assert digest(src)==digest(EVID/rel),rel
    for p in (S/'results').glob('*/summary.json'):assert digest(p)==digest(EVID/'short'/p.relative_to(S)),p
    for p in (L/'confirmations').glob('*/attempt-*/summary.json'):assert digest(p)==digest(EVID/'long'/p.relative_to(L)),p
    save(EVID/'components.json',sums)
    puts=[(R/'plan.md',EVID/'plan.md')]
    if (R/'deviations.md').exists():puts.append((R/'deviations.md',EVID/'deviations.md'))
    for p in (L/'ready.json',):assert p.is_file()
    for f in ('legacy32','independent32'):
        puts.append((Path('/private/tmp/step20-model/fixtures')/(f+'.csv'),EVID/'fixtures'/(f+'.csv')))
        puts.append((Path('/private/tmp/step20-model/results')/f/'hashes.csv',EVID/'fixtures'/(f+'-prior-hashes.csv')))
    puts.append((Path('/private/tmp/step19-fixture/excerpt-LICENSE.txt'),EVID/'fixtures/source-license.txt'))
    for src,dst in puts:put(src,dst)
    compact(R/'fixtures',EVID/'fixtures',{'.md','.csv','.json'})
    compact(R/'control',EVID/'control',{'.py'})
    compact(R/'dispatch',EVID/'dispatch',{'.py','.inc','.java','.m','.json'})
    compact(R/'results',EVID/'runs',{'.csv','.json','.md','.log'})
    compact(R/'queue',EVID/'queue',{'.json'})
    for src,dst in [(R/'results',RAW/'campaign'),(S/'results',RAW/'short'),(L/'results',RAW/'long'),(K/'results',RAW/'kernel-probes'),(K/'qualification'/pkg/'conformance',RAW/'conformance')]:
        copy_raw(src,dst)
    if (L/'confirmations').exists():copy_raw(L/'confirmations',RAW/'long-confirmations')
    # Keep all tested Java dependencies, avoiding repeated copies of shared JARs.
    binaries={}
    for stagepkg in ['bench',pkg,'only4','only32','both','bench2','two4','twoBoth']:
        p=K/'packages'/stagepkg/'artifacts.json'
        if p.exists():
            for f,h in get(p).items():
                jar=Path(f)
                if jar.suffix=='.jar':
                    target=RAW/'packages'/h/jar.name
                    if not target.exists():put(jar,target)
                    assert digest(target)==h
                    binaries[f]=target.relative_to(RAW).as_posix()
    save(RAW/'jar-locations.json',binaries)
    for p in (Path('/private/tmp/nnjava-step14-4k/session/build/native'),R/'dispatch/libstep21observe.dylib'):
        put(p,RAW/'packages'/p.name)
    (RAW/'SHA256SUMS').write_text(make_manifest(RAW));(EVID/'SHA256SUMS').write_text(make_manifest(EVID))
    report=H/'docs'/(NAME+'.md');put(report,DUR/report.name)
    with tempfile.TemporaryDirectory(dir=DUR) as tmp:
        zpath=Path(tmp)/ARCHIVE.name
        index=[(report,report.name)]+[(p,'evidence/'+NAME+'/'+p.relative_to(EVID).as_posix()) for p in files(EVID)]
        with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
            for p,n in index:z.write(p,n)
            z.writestr('SHA256SUMS',''.join(digest(p)+'  '+n+'\n' for p,n in sorted(index,key=lambda v:v[1])))
        count=verified_zip(zpath);os.replace(zpath,ARCHIVE)
    h=digest(ARCHIVE);(DUR/(ARCHIVE.name+'.sha256')).write_text(h+'  '+ARCHIVE.name+'\n')
    result=dict(archive=str(ARCHIVE),files=count,bytes=ARCHIVE.stat().st_size,sha256=h,raw=str(RAW),raw_sha256=digest(RAW/'SHA256SUMS'))
    save(DUR/'delivery.json',result);print(result,flush=True)
if __name__=='__main__':package()
