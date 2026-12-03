"""Build a verified compact review plus a full local copy of the Step 22 experiments."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT=Path('/private/tmp/step22')
DEST=Path('/Users/larrymitchell/Dynamis/Layer1-Foundation/vectrix/target/DynamisGPU-Step22')
GROUPS={'pinned':Path('/private/tmp/step22-pinned'),'selective-kv':Path('/private/tmp/step22-capture'),
        'shared-prefix':Path('/private/tmp/step22-shared'),'four-requests':Path('/private/tmp/step22-four')}
def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def load(path): return json.loads(path.read_text())
def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def manifest(folder):
    return {p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}

def copy_raw():
    raw=DEST/'raw';raw.mkdir(exist_ok=True)
    for name,source in {'campaign':ROOT,**GROUPS}.items():
        target=raw/name
        if target.exists(): continue
        tmp=raw/(name+'.partial')
        if tmp.exists(): raise RuntimeError(f'Incomplete raw copy {tmp}')
        copy=subprocess.run(['/bin/cp','-cR',str(source),str(tmp)],capture_output=True,text=True)
        if copy.returncode:
            shutil.copytree(source,tmp,symlinks=True,dirs_exist_ok=True)
        tmp.rename(target)
    external={}
    for receipt in [GROUPS['pinned']/'ready.json', GROUPS['selective-kv']/'ready.json']:
        for path,d in load(receipt)['pins'].items():
            p=Path(path)
            if any(p.is_relative_to(base) for base in GROUPS.values()):continue
            if p.stat().st_size>350_000_000:continue
            if sha(p)!=d: raise RuntimeError('External dependency differs '+str(p))
            mirror=raw/'dependencies'/d[:12]/p.name
            mirror.parent.mkdir(parents=True,exist_ok=True)
            if not mirror.exists():
                attempt=subprocess.run(['/bin/cp','-c',p,mirror],capture_output=True)
                if attempt.returncode:shutil.copy2(p,mirror)
            external[path]={'location':str(mirror.relative_to(raw)),'sha256':d}
    write(raw/'external-inputs.json',external)
    return raw

def validate_timeline():
    lock=load(ROOT/'lock.json')
    assert lock['released'] and not list(ROOT.glob('*.writing'))
    prev=lock['acquired'];ledger=[]
    jobs=list((ROOT/'jobs').glob('*.json'))
    receipts=[load(f) for f in (ROOT/'stages').glob('*.json')]
    assert len(jobs)==len(receipts)
    for r in sorted(receipts,key=lambda x:x['start_utc']):
        assert prev<=r['start_utc']<=r['end_utc']<=lock['released']
        ticket=ROOT/'jobs'/r['ticket']
        assert sha(ticket)==r['ticket_sha256']
        if 'log_sha256' in r: assert sha(ROOT/'stages'/ticket.with_suffix('.log').name)==r['log_sha256']
        assert 'exit' in r
        ledger.append(r);prev=r['end_utc']
    expected={('pinned',('short4',)),('pinned',('legacy32',)),('pinned',('independent32',)),('capture',('legacy32',)),
              ('capture',('independent32',)),('capture',('retrieval32',)),('shared',()),('shared',('four-model',)),('shared',('facts-model',))}
    assert expected<={(load(ROOT/'jobs'/r['ticket'])['kind'],tuple(r['args'])) for r in ledger if r['exit']==0}
    return ledger

def main():
    receipts=validate_timeline()
    report=ROOT/'benchmarks-1.15-step22.md'
    assert report.is_file()
    review=DEST/'review';review.mkdir(exist_ok=True)
    report_text=report.read_text()
    for label in (*GROUPS,'campaign'):
        report_text=report_text.replace(']('+label+'/','](review/'+label+'/')
    (DEST/report.name).write_text(report_text)
    shutil.copy2(report,review/report.name)
    for name,archive in [('pinned','Step22-pinned-review.zip'),('selective-kv','Step22-selective-capture-review.zip'),
                         ('shared-prefix','step22-shared-review.zip')]:
        folder=GROUPS[name]
        package=folder/archive
        with zipfile.ZipFile(package) as z:
            assert z.testzip() is None
            for member in z.infolist():
                path=Path(member.filename)
                if path.is_absolute() or '..' in path.parts or member.file_size>80_000_000: raise ValueError(path)
            z.extractall(review/name)
        shutil.copy2(folder/'findings.md',review/name/'findings.md')
    facts=GROUPS['four-requests']/'fact-test'
    with zipfile.ZipFile(facts/'Step22-four-facts-review.zip') as z:
        assert z.testzip() is None and all(not Path(m.filename).is_absolute() and '..' not in Path(m.filename).parts
                                          and m.file_size<80_000_000 for m in z.infolist())
        z.extractall(review/'four-requests/fact-test')
    shutil.copy2(facts/'findings.md',review/'four-requests/fact-test/findings.md')
    four=GROUPS['four-requests'];d=Path(load(four/'summary.json')['attempt'])
    paths=[*four.glob('*.md'),*four.glob('*.py'),*four.glob('*.inc'),*four.glob('*.patch'),*four.glob('*.json'),
           *four.glob('src/*.java'),*d.glob('*.csv'),*d.glob('*.json'),*d.glob('*.txt'),d/'java.log']
    for p in paths:
        dst=review/'four-requests'/(p.relative_to(d) if p.is_relative_to(d) else p.relative_to(four))
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dst)
    for p in [ROOT/'plan.md',ROOT/'lock.json',*sorted((ROOT/'stages').glob('*.json')),*sorted((ROOT/'stages').glob('*.log')),
              *sorted((ROOT/'jobs').glob('*.json')),*sorted((ROOT/'control').glob('*.py'))]:
        dst=review/'campaign'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    (review/'README.md').write_text('Open [the Step 22 report](benchmarks-1.15-step22.md). The four evidence directories contain the inputs, code, summaries, and compact measurements. The full hardware tensors and vocabulary outputs remain in the machine-local raw directory. The root SHA256SUMS covers every included evidence file.\n')
    index=manifest(review)
    index.pop('SHA256SUMS',None)
    (review/'SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n,h in sorted(index.items())))
    archive=DEST/'DynamisGPU-Step22-review.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(review.rglob('*')):
            if f.is_file(): z.write(f,f.relative_to(review).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(index)|{'SHA256SUMS'}
        for n,h in index.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
    raw=copy_raw()
    raw_index=manifest(raw)
    write(DEST/'raw-sha256.json',raw_index)
    (DEST/(archive.name+'.sha256')).write_text(sha(archive)+'  '+archive.name+'\n')
    record={'report':str(DEST/report.name),'archive':str(archive),'bytes':archive.stat().st_size,'members':len(index)+1,
            'zip_sha256':sha(archive),'raw_sha256':sha(DEST/'raw-sha256.json'),'raw_files':len(raw_index),
            'successful_gpu_stages':sum(r['exit']==0 for r in receipts),'all_gpu_attempts':len(receipts)}
    write(DEST/'delivery.json',record)
    print(json.dumps(record,indent=2))
if __name__=='__main__':main()
