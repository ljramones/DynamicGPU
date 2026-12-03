"""Finish the local Step 21 handoff after the shared hardware campaign closes."""
import subprocess,sys,time,zipfile
from pathlib import Path
from campaign import write
import results_report as report
from results_report import R,K,L,S,H,NAME,read
from archive_utils import digest
import interpret,docs,pack
from verify_delivery import verify
def git(*args):return subprocess.check_output(['git','-C',str(H),*map(str,args)],text=True).strip()
def wait_path(p):
    while not p.exists():time.sleep(3)
def recheck_components():
    subprocess.run([sys.executable,'-B',str(L/'verify.py')],check=True)
    subprocess.run([sys.executable,'-B',str(S/'review.py')],check=True)
    subprocess.run([sys.executable,'-B',str(K/'verify.py')],check=True)
def main():
    wait_path(R/'results/selection.json');d=read(R/'results/selection.json')
    while not read(R/'results/campaign-lock.json').get('released'):time.sleep(2)
    jobs=pack.timeline()
    notes=['The first candidate-only mock test used the wrong expected split at 4,096 keys. The expectation was corrected to 32 partitions of 128 before GPU timing began. The old mock log and final passing checks are preserved.',
           'All GPU stages used one OS lock file. The first 4K comparison released its original stage lease directly to the continuously locked overnight controller, which held the same lock until final qualification finished. The job timeline verifies zero overlapping hardware jobs.']
    failed=[j for j in jobs if j['exit']]
    for j in failed:
        receipt=R/'results/recovered'/(j['stage']+'.json')
        if receipt.is_file():notes.append(f"The operational attempt {j['stage']} exited {j['exit']}. "+read(receipt)['cause']+' The accepted retry is recorded separately.')
        else:notes.append(f"Stage {j['stage']} exited {j['exit']}. See its execution transcript.")
    (R/'deviations.md').write_text('\n\n'.join(notes)+'\n')
    code=d['package'];prov=read(K/'packages'/code/'provenance.json')['sources']['exact'];rev=prov['revision']
    if code!='stock' and git('rev-parse','HEAD')!=rev:
        git('fetch','-q',prov['repo'],rev)
        git('merge','--ff-only',rev)
    recheck_components()
    interpret.main();report.render();docs.main()
    pack.package()
    git('add','AGENTS.md','docs/primitives.md','docs/'+NAME+'.md')
    git('add','-f','docs/evidence/'+NAME)
    if git('diff','--cached','--name-only'):
        git('commit','-qm','docs(perf): record Step 21 attention and resident decode qualification')
    verify(H,raw=True)
    p=H/'docs'/(NAME+'.md');tip=git('rev-parse','HEAD')
    write(R/'integrate-ready.json',dict(head=tip,report_sha256=digest(p)))
    print('Evidence and local fast-forward authorized',tip,flush=True)
if __name__=='__main__':main()
