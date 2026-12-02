"""Build the conditional 2-head candidate after release of the exact4 decision."""
from pathlib import Path
import subprocess,sys
from build import ROOT,read,write,sha,make,NS,PKG
from probe import lockfd
fd=lockfd()
short=Path('/private/tmp/step21-short')
for f,h in read(ROOT/'group-ready.json')['files'].items():assert sha(f)==h,f
primary=read(short/'results/exact4/summary.json')
confirm=[p for p in sorted(short.glob('results/mixed-*/summary.json')) if Path(read(p)['package']).name in ('only4','both') and not read(p)['passed']]
if primary['passed'] and not confirm:
    raise RuntimeError('Grouped candidate requires an exact4 primary miss or a completed clean mixed confirmation miss.')
write(ROOT/'group-build-admission.json',dict(primary=sha(short/'results/exact4/summary.json'),failed_confirmations={str(p):sha(p) for p in confirm}))
for kind in ['bench2','two4','twoBoth']:
    # Interrupted compilation cannot supply a shader or source for a fresh attempt.
    src=ROOT/'source'/kind
    if src.is_dir() and not (ROOT/'packages'/kind/'ready.json').exists():
        import subprocess
        dirty=subprocess.check_output(['git','-C',str(src),'status','--porcelain','--untracked-files=no']).strip()
        if dirty:
            attempts=ROOT/'failures';attempts.mkdir(exist_ok=True)
            src.rename(attempts/(kind+'-source-'+str(1+len(list(attempts.glob(kind+'-source-*'))))))
    make(kind)
    pkg=ROOT/'packages'/kind;cp=read(pkg/'arms.json')['exact'];extra=read('/private/tmp/step20-kernels/testcp.json')
    # Hardware runner for the forced partial-buffer oracle; JUnit lifecycle from its parent fixture.
    raw=Path('/private/tmp/step20-kernels/qualification/exact/qualified-source/dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/MetalAttentionTest.java')
    p=ROOT/'source'/kind/'dynamis-gpu-primitives/src/test/java'/NS/'MetalAttentionTest.java'
    main=pkg/'Step21HeadReplay.java'
    old=Path('/private/tmp/step19-kernels/Step19ReplayMain.java')
    if not old.exists():old=Path('/private/tmp/step20-page/Step19ReplayMain.java')
    txt=old.read_text().replace('Step19ReplayMain','Step21HeadReplay').replace('mutatedFullPartitionRecordingMatchesOrdinaryDecode()','mutatedHeadPairRecordingMatchesOrdinaryDecode()')
    main.write_text(txt)
    subprocess.run(['javac','-g','--release','25','-cp',':'.join(cp+extra),'-d',str(pkg/'tests'),str(p),str(main)],check=True)
    f=pkg/'tests'/NS/'Step21HeadReplay.class';assert f.exists()
    write(pkg/'replay-ready.json',dict(test_sha256=sha(p),runner_sha256=sha(f),source=read(pkg/'provenance.json')['sources']['exact']['revision']))
print('Prepared grouped packages and raw replay oracle.')
