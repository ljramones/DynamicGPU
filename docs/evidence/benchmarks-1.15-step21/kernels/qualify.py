"""Qualify the selected clean source and verify tested class bytes and each suite receipt."""
from pathlib import Path
import argparse,json,subprocess,sys,os,shutil,zipfile
from build import sha,read,write,git
from probe import lockfd
r=Path(__file__).resolve().parent
def main(pkg):
    fd=lockfd();pkg=pkg.resolve();code=pkg.name
    if code=='stock':
        from stock import verify
        verify();return
    assert code in ['only4','only32','both','two4','twoBoth']
    source=read(pkg/'provenance.json')['sources']['exact']
    repo=Path(source['repo']);rev=source['revision']
    assert git(repo,'rev-parse','HEAD')==rev
    for f,h in read(pkg/'artifacts.json').items():assert sha(f)==h
    dest=r/'qualification'/code;dest.mkdir(parents=True,exist_ok=True)
    checkout=dest/'qualified-source'
    if not checkout.exists():subprocess.run(['git','clone','-q','--shared',str(repo),str(checkout)],check=True)
    git(checkout,'checkout','-q','--detach',rev)
    if not (dest/'m2').exists():(dest/'m2').symlink_to('/private/tmp/step18-joint/m2',target_is_directory=True)
    prior=Path('/private/tmp/step20-kernels/subsets/only24/qualification/exact')
    for name in ['qualify.py','all-profiles.py']:shutil.copy2(prior/name,dest/name)
    if code.startswith('two'):
        f=dest/'qualify.py';t=f.read_text().replace("names.append('mutatedFullPartitionRecordingMatchesOrdinaryDecode')","names.extend(['mutatedFullPartitionRecordingMatchesOrdinaryDecode','mutatedHeadPairRecordingMatchesOrdinaryDecode'])");f.write_text(t)
    write(dest/'revisions.json',dict(gpu=rev))
    subprocess.run([sys.executable,'-B',dest/'all-profiles.py'],pass_fds=(fd,),check=True)
    exits=read(dest/'profile-exits.json');assert set(exits)=={'portable','metal','moltenvk','lavapipe','cross'} and all(v==0 for v in exits.values())
    verified={}
    for p in exits:
        rr=sorted((dest/'conformance'/p).glob('*/result.json'),key=lambda v:int(v.parent.name))[-1];rec=read(rr);assert rec['revision']==rev and rec['passed'] and rec['exit_code']==0 and rec['reported']['failures']==rec['reported']['errors']==0 and all(rec['specific'].values()) and rec['log_sha256']==sha(rr.parent/'stdout.log')
        verified[p]=dict(reported=rec['reported'],receipt_sha256=sha(rr),log_sha256=rec['log_sha256'])
    jar=read(pkg/'arms.json')['exact'][3];target=checkout/'dynamis-gpu-primitives/target/classes';entries={}
    with zipfile.ZipFile(jar) as z:
        for n in read(pkg/'provenance.json')['changed_jar_entries']:
            h=sha(target/n);assert z.read(n)==(target/n).read_bytes(),n;entries[n]=h
    write(dest/'verified.json',dict(source=rev,jar_sha256=sha(jar),members=entries,profiles=verified))
    print('PASS all five profiles, tested source and package:',code,rev,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);main(p.parse_args().package)
