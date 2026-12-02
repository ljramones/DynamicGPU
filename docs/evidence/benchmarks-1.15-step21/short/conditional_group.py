"""Run the sole grouped fallback after a fresh 4K package confirmation rejects exact4."""
import argparse
from common import ROOT,PACKAGES,sha,read,pin,dump,lockfd
from run import check_package,fresh
from analyze import summarize

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--package',type=__import__('pathlib').Path,default=PACKAGES/'bench2')
    p.add_argument('--mixed-summary',type=__import__('pathlib').Path,required=True)
    a=p.parse_args()
    fd=lockfd()
    sealed=read(ROOT/'conditional-ready.json')
    assert sealed['controller']==sha(__file__) and sealed['primary_protocol']==sha(ROOT/'ready.json')
    pin(read(ROOT/'ready.json')['pins'])
    exact=read(ROOT/'results/exact4/summary.json');assert exact['passed'] and exact['stage']=='exact4'
    confirm=read(a.mixed_summary)
    assert confirm['stage']=='mixed' and not confirm['passed']
    from pathlib import Path
    assert Path(confirm['package']).name in ('only4','both')
    assert a.mixed_summary.resolve()==(ROOT/'results'/('mixed-'+Path(confirm['package']).name)/'summary.json').resolve()
    # Preserve the original decision and prohibit reruns for speed.
    out=ROOT/'results/group4';out.mkdir(parents=True,exist_ok=True)
    admission=dict(controller_sha256=sha(__file__),exact_sha256=sha(ROOT/'results/exact4/summary.json'),mixed_sha256=sha(a.mixed_summary),mixed_summary=str(a.mixed_summary))
    r=out/'fallback-admission.json'
    if r.exists():assert read(r)==admission
    else:dump(r,admission)
    arms=check_package(a.package,'group4')
    attempts=[fresh('group4',f,a.package,out,arms,fd) for f in (1,2)]
    summarize('group4',a.package,attempts,out)
if __name__=='__main__':main()
