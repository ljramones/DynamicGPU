"""Collect Step 24's component packets, validate their checksums and install the results locally."""
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

R=Path('/private/tmp/step24')
DEST=Path('/Users/larrymitchell/Dynamis/Layer1-Foundation/vectrix/target/DynamisGPU-Step24')
REVIEW=DEST/'review'
GPU=Path('/private/tmp/step24-handoff')
NN=Path('/private/tmp/step24-nnjava')
BASE='b0cec7f1b48af1b43676cc379b581b414f0c9750'
NBASE='2438b75a49ac6c545187199f0326e038a8f01665'
GROUPS={k:Path('/private/tmp/step24-'+k) for k in ('serving','quality','loomport')}
DOC='benchmarks-1.15-step24.md'
ED='docs/evidence/benchmarks-1.15-step24'
PACKET=Path('/Users/larrymitchell/Downloads/NNJava-Step23-Review-and-Step24-Experiments.zip')
def load(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(p,*args):return subprocess.check_output(['git','-C',str(p),*args],text=True).strip()
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)
def clone(src,dst):
    if dst.exists():return
    dst.parent.mkdir(parents=True,exist_ok=True)
    z=subprocess.run(['/bin/cp','-cR' if src.is_dir() else '-c',str(src),str(dst)],capture_output=True)
    if z.returncode:
        if src.is_dir():shutil.copytree(src,dst,symlinks=True)
        else:shutil.copy2(src,dst)
def unpack(folder,dest):
    packet=load(folder/'packet.json')
    name=packet.get('file') or packet['archive'];file=Path(name)
    assert sha(file)==packet['sha256']
    with zipfile.ZipFile(file) as z:
        names=[n for n in z.namelist() if not n.endswith('/')]
        assert z.testzip() is None and len(set(names))==len(names)
        manifest=next(n for n in ('SHA256SUMS','SHA256SUMS.txt') if n in names)
        hashes={item.split('  ',1)[1]:item.split('  ',1)[0] for item in z.read(manifest).decode().splitlines() if item}
        assert set(hashes)|{manifest}==set(names)
        for name in names:
            p=Path(name);assert not p.is_absolute() and '..' not in p.parts and z.getinfo(name).file_size<40_000_000
            data=z.read(name)
            if name in hashes:assert hashlib.sha256(data).hexdigest()==hashes[name]
            f=dest/p;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(data)
    assert (dest/'findings.md').is_file()
def verify_timeline():
    lock=load(R/'lock.json'); prior=lock['acquired'];ledger=[]
    jobs={p.name:p for p in (R/'jobs').glob('*.json')}
    completed=[load(p) for p in (R/'stages').glob('*.json')]
    assert len(completed)==len(jobs)
    for a in sorted(completed,key=lambda q:q['start_utc']):
        assert prior<=a['start_utc']<=a['end_utc']<=lock['released'];prior=a['end_utc']
        assert a['ticket_sha256']==sha(jobs[a['ticket']])
        if 'log_sha256' in a:assert a['log_sha256']==sha((R/'stages'/a['ticket']).with_suffix('.log'))
        ledger.append(a)
    return ledger
def rebase(report,prefix):
    for n in ('serving','quality','loomport','campaign','audit','code'):
        report=report.replace(']('+n+'/',']('+prefix+n+'/')
    return report
def links(p):
    for n in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        if '://' not in n and not n.startswith('#'):assert (p.parent/n.split('#')[0]).exists(),(str(p),n)
def raw():
    dest=DEST/'raw'
    for k,w in GROUPS.items():
        clone(w/'results',dest/k/'results')
        for f in sorted(w.glob('*.json')):clone(f,dest/k/f.name)
        for current in (dest/k/'results').glob('*/latest'):
            if current.is_symlink():
                target=current.readlink().name
                assert target.startswith('attempt-') and (current.parent/target).is_dir()
                if str(current.readlink())!=target:
                    temp=current.with_name('relative-link.new');temp.symlink_to(target);temp.replace(current)
    for k in ('control','prose','jobs','stages','audit','superseded'):clone(R/k,dest/'campaign'/k)
    for f in (R/'lock.json',R/'environment.json',R/DOC,PACKET):clone(f,dest/'campaign'/f.name)
    hashes={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    (DEST/'raw-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    return len(hashes)
def package():
    stages=verify_timeline()
    REVIEW.mkdir(parents=True,exist_ok=True)
    for name,src in GROUPS.items():unpack(src,REVIEW/name)
    for k in ('control','prose','jobs','stages','audit','superseded'):
        for src in (R/k).rglob('*'):
            if src.is_file() and '__pycache__' not in src.parts:copy(src,REVIEW/(k if k=='audit' else 'campaign/'+k)/src.relative_to(R/k))
    for p in ('lock.json','environment.json'):copy(R/p,REVIEW/'campaign'/p)
    with zipfile.ZipFile(PACKET) as z:
        (REVIEW/'campaign/astra-review.md').write_bytes(z.read('README.md'))
    nnrev=git(NN,'rev-parse','HEAD')
    c=REVIEW/'code';c.mkdir(exist_ok=True)
    # Incremental bundle can be verified in the canonical NNJava repository.
    bundle=c/'NNJava-step24.bundle'
    subprocess.run(['git','-C',NN,'bundle','create',str(bundle),'refs/heads/perf/step24','^'+NBASE],check=True)
    subprocess.run(['git','-C',NN,'bundle','verify',str(bundle)],check=True,capture_output=True)
    (c/'revision.json').write_text(json.dumps(dict(base=NBASE,revision=nnrev,commits=git(NN,'log','--oneline',NBASE+'..'+nnrev).splitlines()),indent=2)+'\n')
    report=(R/DOC).read_text()
    (REVIEW/DOC).write_text(report);links(REVIEW/DOC)
    (DEST/DOC).write_text(rebase(report,'review/'));links(DEST/DOC)
    files={p.relative_to(REVIEW).as_posix():sha(p) for p in sorted(REVIEW.rglob('*')) if p.is_file() and p!=REVIEW/'SHA256SUMS'}
    (REVIEW/'SHA256SUMS').write_text(''.join(f'{h}  {p}\n' for p,h in files.items()))
    archive=DEST/'DynamisGPU-Step24-review.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for p in sorted(REVIEW.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(REVIEW))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(files)|{'SHA256SUMS'}
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in files.items())
    r=dict(nnjava=nnrev,zip=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),verified_entries=len(files),raw_files=raw(),
           attempts=len(stages),succeeded=sum(a['exit']==0 for a in stages),raw_manifest_sha256=sha(DEST/'raw-sha256.json'))
    (DEST/'delivery.json').write_text(json.dumps(r,indent=2)+'\n')
    (DEST/(archive.name+'.sha256')).write_text(r['sha256']+'  '+archive.name+'\n')
    print(r,flush=True)
def install():
    assert git(GPU,'rev-parse','HEAD')==BASE
    shutil.copytree(REVIEW,GPU/ED,dirs_exist_ok=True)
    (GPU/ED/'.gitattributes').write_text('* -text\n')
    doc=GPU/'docs'/DOC;doc.write_text(rebase((R/DOC).read_text(),'evidence/benchmarks-1.15-step24/'))
    links(doc)
    p=GPU/'AGENTS.md';s=p.read_text();mark='- **Releases:**';assert s.count(mark)==1
    p.write_text(s.replace(mark,'- For independently delivered packed requests, the Loom reference adapter, and unrestricted two-hop answers, see [Step 24](docs/benchmarks-1.15-step24.md).\n'+mark))
    git(GPU,'add','--','AGENTS.md','docs/'+DOC);git(GPU,'add','-f','--',ED)
    git(GPU,'commit','-m','docs(perf): qualify private request delivery and the Loom reference adapter')
    verify_git(GPU)
    receipt=dict(nnjava=git(NN,'rev-parse','HEAD'),gpu=git(GPU,'rev-parse','HEAD'),doc_sha256=sha(doc))
    temp=R/'install-receipt.new';temp.write_text(json.dumps(receipt)+'\n');temp.replace(R/'ready-to-install.json')
def verify_git(repo):
    tree=subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','-z','HEAD','--',ED]).split(b'\0')
    objects={f.split(b'\t',1)[1].decode():f.split(b'\t',1)[0].split()[2].decode() for f in tree if f}
    for p in REVIEW.rglob('*'):
        if p.is_file():
            data=p.read_bytes()
            h=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            assert objects[ED+'/'+p.relative_to(REVIEW).as_posix()]==h,p
    links(repo/'docs'/DOC)
    print('All compact evidence matches the checked-in Git blobs.')
