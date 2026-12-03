"""Assemble a checksum-authenticated Step 20 kernel evidence packet from accepted hardware attempts."""
import shutil
import subprocess
import sys
import tempfile
import zipfile
from common import *
from verify import audit_isolated,audit_replay
def packet():
    check_tools();pack=packages();iso=audit_isolated();replay=audit_replay()
    final=ROOT/'results/kernel-findings.md'
    q=ROOT/'qualification/exact'
    accepted=read(q/'profile-exits.json')
    names=['portable','metal','moltenvk','lavapipe','cross']
    assert all(accepted[n]==0 for n in names)
    profiles={}
    for n in names:
        receipts=sorted((q/'conformance'/n).glob('*/result.json'),key=lambda f:int(f.parent.name))
        p=receipts[-1]; a=read(p);assert a['passed'] and a['exit_code']==0
        assert a['revision']==read(ROOT/'package/provenance.json')['sources']['exact']['revision']
        assert sha(p.parent/'stdout.log')==a['log_sha256']
        profiles[n]=a['reported']
    body=['# Step 20 · Exact 256-key partition qualification',
    'Two seeded input sets and two distinct physical page maps cover every visible length in 24,574–24,703 and 32,768–33,281 inclusive. At each length the ordinary packaged encoders exposed the selected entry, 256-key split width and GPU grid before submission. FP16 outputs were compared to an independently accumulated CPU reference.',
    f"Across the two packages, both seeds and both page layouts, {iso['native_grid_dispatches_checked']:,} main dispatches were checked. Each package produced {iso['output_halves_per_arm']:,} checked FP16 values. All values matched across packages and layouts. The largest absolute difference against the CPU reference was {iso['worst_cpu_error']:.8f}.",
    '| Occupied prefix | Physical page map | Median exact / stock GPU time | Paired wins |','|---:|---|---:|---:|']
    for c in sorted(iso['paired_cells'],key=lambda c:(c['occupied'],c['layout'])):
        body.append(f"| {c['occupied']:,} | {c['layout']} | {c['median_ratio']:.4f} | {c['wins']}/{c['pairs']} |")
    body.extend(['','Each timed window is 128 successive single-token dispatches over two layers. Medians pool the paired ratios over seeds. These timings measure attention in isolation. The packaged model comparison measures user-visible response time and determines the accepted range.',
        '',f"The mutable-recording checks covered {replay['full_public_updates']} complete output comparisons ({replay['fp16_values']:,} FP16 results) with output poisoning before replay. All preserved the freshly encoded outputs. The lower-level regression also compared the FP32 split partials byte for byte under six geometry and layout mutations.",
        '', '| Profile | Reported tests | Skipped | Failures | Errors |','|---|---:|---:|---:|---:|'])
    for n,a in profiles.items():body.append(f"| {n} | {a['tests']} | {a['skipped']} | {a['failures']} | {a['errors']} |")
    body.extend(['','All five suites ran on the combined-range source. Any one-range-only promotion requires the separate subset package and its own source qualification.',''])
    if (ROOT/'results/verified-selection.json').is_file():
        selected=read(ROOT/'results/verified-selection.json')
        if selected.get('selected_package'):
            body.extend([f"The selected package uses revision `{selected['source_revision']}`. Its changed class bytes match the Maven build used for all five successful profiles. The probe table above used the combined candidate. The final selected package adds only the fixture range that passed the fresh packaged confirmation.",''])
    final.write_text('\n'.join(body))
    with tempfile.TemporaryDirectory() as tmp:
        td=Path(tmp);box=td/'evidence';box.mkdir()
        def put(src,rel=None):
            f=Path(src); dest=box/(Path(rel) if rel else f.relative_to(ROOT));dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
        for file in ['PROTOCOL.md','build.py','qualify.py','common.py','probe.py','replay.py','Step20Probe.java','prepare.py','prepare-probe.py','probe-ready.json','verify-selected.py','subsets.py','verify.py','packet.py','testcp.json']:put(ROOT/file)
        for n in ['','subsets/only24','subsets/only32']:
            loc=ROOT/n
            for f in (loc/'package').iterdir():
                if f.is_file() and f.suffix in ['.json','.log','.patch','.java']:put(f)
            for f in ['build.py','qualify.py']:
                if n:put(loc/f)
            if (loc/'qualification/exact/profile-exits.json').exists():
                qual=loc/'qualification/exact';put(qual/'profile-exits.json')
                for f in (qual/'conformance').glob('*/*/result.json'):put(f)
        for f in (ROOT/'results').rglob('*'):
            if f.is_file() and f.suffix in {'.csv','.json','.log','.md'}:put(f)
        for f in ['qualify.py','all-profiles.py']:
            put(Path('/private/tmp/step18-joint')/f,Path('support')/f)
        for f in ['Step19ReplayMain.java','Step19AbiSmoke.java']:
            put(Path('/private/tmp/step19-kernels')/f,Path('support')/f)
        sums=box/'SHA256SUMS';sums.write_text(''.join(f'{sha(f)}  {f.relative_to(box)}\n' for f in sorted(box.rglob('*')) if f.is_file() and f!=sums))
        dest=ROOT/'Step20-kernel-review.zip'
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
            for f in sorted(box.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(box))
        with zipfile.ZipFile(dest) as z:
            assert z.testzip() is None
            lines=z.read('SHA256SUMS').decode().splitlines()
            assert len(lines)+1==len(z.namelist())
            for line in lines:
                digest,path=line.split('  ',1);assert hashlib.sha256(z.read(path)).hexdigest()==digest
        write(ROOT/'kernel-packet.json',dict(path=str(dest),bytes=dest.stat().st_size,sha256=sha(dest),members=len(lines)+1,profiles=profiles))
if __name__=='__main__':packet()
