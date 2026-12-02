"""Produce an offline review packet, local research raw files and reproducibility checks."""
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

ROOT=Path('/private/tmp/step23')
BASE='39b908ff43783a11d87a52f61b2d5cf6fe71f4bc'
REPO=Path('/private/tmp/step23-handoff')
DEST=Path('/Users/larrymitchell/Dynamis/Layer1-Foundation/vectrix/target/DynamisGPU-Step23')
GROUPS={'private':Path('/private/tmp/step23-private'),'architectures':Path('/private/tmp/step23-arch'),'molt':Path('/private/tmp/step23-molt')}
EVID='docs/evidence/benchmarks-1.15-step23'
DOC='benchmarks-1.15-step23.md'
def load(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def clone(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():return
    cmd=['/bin/cp','-cR' if src.is_dir() else '-c',src,dst]
    z=subprocess.run(cmd,capture_output=True)
    if z.returncode:
        if src.is_dir():shutil.copytree(src,dst,dirs_exist_ok=True,symlinks=True)
        else:shutil.copy2(src,dst)
def rebase_links(text,prefix):
    for name in [*GROUPS,'campaign','audit']:
        text=text.replace(']('+name+'/',']('+prefix+name+'/')
    return text
def links(p):
    for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        if '://' not in target and not (p.parent/target).is_file():raise ValueError((p,target))
def unpack(name,folder,target):
    packet=load(folder/'packet.json')
    path=Path(packet.get('archive') or packet['file'])
    assert sha(path)==packet['sha256'],name
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        files={k for k in z.namelist() if not k.endswith('/')}
        manifest=next(k for k in ['SHA256SUMS','SHA256SUMS.txt'] if k in files)
        dig={v.split('  ',1)[1]:v.split('  ',1)[0] for v in z.read(manifest).decode().splitlines() if v}
        assert files==set(dig)|{manifest}
        for k in sorted(files):
            p=Path(k)
            assert not p.is_absolute() and '..' not in p.parts and z.getinfo(k).file_size<40_000_000,k
            contents=z.read(k)
            if k in dig:assert hashlib.sha256(contents).hexdigest()==dig[k]
            (target/p).parent.mkdir(parents=True,exist_ok=True);(target/p).write_bytes(contents)
    assert (target/'findings.md').is_file()
def timeline():
    l=load(ROOT/'lock.json');a=l['acquired'];done=[]
    for entry in sorted([load(p) for p in (ROOT/'stages').glob('*.json')],key=lambda r:r['start_utc']):
        assert a<=entry['start_utc']<=entry['end_utc']<=l['released']
        assert sha(ROOT/'jobs'/entry['ticket'])==entry['ticket_sha256']
        if 'log_sha256' in entry:assert sha(ROOT/'stages'/Path(entry['ticket']).with_suffix('.log'))==entry['log_sha256']
        done.append(entry);a=entry['end_utc']
    assert len(done)==len(list((ROOT/'jobs').glob('*.json')))
    return done
def copy_raw():
    raw=DEST/'raw';raw.mkdir(exist_ok=True)
    clone(ROOT,raw/'campaign');clone(Path('/private/tmp/step23-fixture'),raw/'private-questions-holdout')
    clone(GROUPS['private'],raw/'private')
    for src in GROUPS['molt'].iterdir():
        if src.name!='__pycache__':clone(src,raw/'molt'/src.name)
    for src in GROUPS['architectures'].iterdir():
        if src.name not in ('env4','env5','uv','hf-cache','__pycache__','assets'):
            clone(src,raw/'architectures'/src.name)
    # Retain the exact released checkpoints in the machine-local raw directory only.
    clone(GROUPS['architectures']/'assets',raw/'released-checkpoints')
    hashes={p.relative_to(raw).as_posix():sha(p) for p in sorted(raw.rglob('*')) if p.is_file()}
    (DEST/'raw-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    for receipt in GROUPS['architectures'].glob('meta/*-verified.json'):
        key=receipt.name.split('-')[0]
        for path,meta in load(receipt)['files'].items():
            assert hashes['released-checkpoints/'+key+'/'+path]==meta['sha256']
    return len(hashes)
def main():
    receipts=timeline()
    review=DEST/'review';review.mkdir(exist_ok=True)
    for name,folder in GROUPS.items():unpack(name,folder,review/name)
    for src in [ROOT/'plan.md',ROOT/'lock.json',*sorted((ROOT/'control').glob('*.py')),*sorted((ROOT/'stages').glob('*.*')),
                *sorted((ROOT/'jobs').glob('*.json')),*sorted((ROOT/'held-out').glob('*.*')),
                *sorted((ROOT/'graded').glob('*.*')),*list(ROOT.glob('holdout-decision.json'))]:
        dst=review/'campaign'/src.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    if (ROOT/'audit').is_dir():shutil.copytree(ROOT/'audit',review/'audit',dirs_exist_ok=True)
    r=(ROOT/DOC).read_text()
    (review/DOC).write_text(r);links(review/DOC)
    (DEST/DOC).write_text(rebase_links(r,'review/'));links(DEST/DOC)
    manifest={p.relative_to(review).as_posix():sha(p) for p in sorted(review.rglob('*')) if p.is_file() and p!=review/'SHA256SUMS'}
    (review/'SHA256SUMS').write_text(''.join(f'{h}  {k}\n' for k,h in manifest.items()))
    archive=DEST/'DynamisGPU-Step23-review.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(review.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(review))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(manifest)|{'SHA256SUMS'}
        for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
    raw_count=copy_raw()
    rec=dict(zip=str(archive),zip_bytes=archive.stat().st_size,zip_sha256=sha(archive),zip_members=len(manifest)+1,
             raw_files=raw_count,raw_manifest_sha256=sha(DEST/'raw-sha256.json'),
             successful_stages=sum(s['exit']==0 for s in receipts),all_attempts=len(receipts))
    (DEST/'delivery.json').write_text(json.dumps(rec,indent=2)+'\n')
    (DEST/(archive.name+'.sha256')).write_text(rec['zip_sha256']+'  '+archive.name+'\n')
    print(json.dumps(rec,indent=2),flush=True)
def git(repo,*args):return subprocess.check_output(['git','-C',repo,*args],text=True).strip()
def handoff():
    assert git(REPO,'rev-parse','HEAD')==BASE
    shutil.copytree(DEST/'review',REPO/EVID,dirs_exist_ok=True)
    (REPO/EVID/'.gitattributes').write_text('* -text\n')
    (REPO/'docs'/DOC).write_text(rebase_links((ROOT/DOC).read_text(),'evidence/benchmarks-1.15-step23/'))
    links(REPO/'docs'/DOC)
    guide=REPO/'AGENTS.md';s=guide.read_text()
    mark='- **Releases:**';assert s.count(mark)==1
    guide.write_text(s.replace(mark,'- For batched private-question ingestion and the LoomFormer, LoopFormer and MoLT research decisions, see [Step 23](docs/benchmarks-1.15-step23.md).\n'+mark))
    git(REPO,'add','--','AGENTS.md','docs/'+DOC);git(REPO,'add','-f','--',EVID)
    names=git(REPO,'diff','--cached','--name-only').splitlines()
    assert all(n in ('AGENTS.md','docs/'+DOC) or n.startswith(EVID+'/') for n in names)
    git(REPO,'commit','-m','docs(perf): record private-question batching and architecture screens')
    rev=git(REPO,'rev-parse','HEAD')
    verify_git(REPO)
    (ROOT/'docs-ready.json').write_text(json.dumps(dict(base=BASE,revision=rev,report_sha256=sha(REPO/'docs'/DOC)))+'\n')
def verify_git(repo):
    tree=subprocess.check_output(['git','-C',repo,'ls-tree','-r','-z','HEAD','--',EVID]).split(b'\0')
    obj={}
    for entry in filter(None,tree):
        hdr,name=entry.split(b'\t',1);obj[name.decode()]=hdr.split()[2].decode()
    for f in (DEST/'review').rglob('*'):
        if f.is_file():
            data=f.read_bytes();h=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            assert obj[EVID+'/'+f.relative_to(DEST/'review').as_posix()]==h,f
    links(repo/'docs'/DOC)
    print('Verified local documentation and all committed compact data at',git(repo,'rev-parse','HEAD'),flush=True)
if __name__=='__main__':
    import sys
    if len(sys.argv)==2:verify_git(Path(sys.argv[1]))
    else:main();handoff()
