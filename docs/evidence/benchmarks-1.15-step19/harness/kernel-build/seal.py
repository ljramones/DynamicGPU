"""Verify all stock resources, compare JAR entry deltas and freeze both independent arms plus the same-graph overlay."""
from pathlib import Path
import hashlib,json,zipfile,subprocess,os,stat
r=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
def filehash(p):return sha(Path(p).read_bytes())
def write(n,x):(r/n).write_text(json.dumps(x,indent=2)+'\n')
def git(repo,*a):return subprocess.check_output(['git','-C',str(repo),*a],text=True).strip()
assert json.loads((r/'shader-build.json').read_text())['exit']==0
prior=Path('/private/tmp/step18-joint');stock=json.loads((prior/'arms.json').read_text())['both']
priorhash=json.loads((prior/'artifacts.json').read_text());assert all(filehash(p)==priorhash[p] for p in stock)
baseline=git(r/'exact','rev-parse','d8be171')
prefix='org/dynamisengine/gpu/primitives/kernels/';name='attn_decode_wave_128_full256'
rr=r/'exact/dynamis-gpu-primitives/src/main/resources'/prefix
manifest='kernels.properties'; jar=Path(stock[3])
def properties(b):return dict(l.split('=',1) for l in b.decode().splitlines() if l and not l.startswith('#'))
pack=r/'jars';pack.mkdir(exist_ok=True)
arms={'stock':stock};diffs={}; receipts={}
with zipfile.ZipFile(jar) as z:
    original={n:z.read(n) for n in z.namelist() if not n.endswith('/')}
cprefix='org/dynamisengine/gpu/primitives/AttentionF16'
new_manifest=(rr/manifest).read_bytes();old_props=properties(original[prefix+manifest]);new_props=properties(new_manifest)
assert all(new_props[k]==v for k,v in old_props.items() if k!='source.sha256')
assert all(k.startswith(name+'.') for k in new_props.keys()-old_props.keys())
assert old_props['source.sha256']!=new_props['source.sha256']
assert new_props[name+'.metal.sha256']==filehash(rr/(name+'.metal'))
assert all(b==(rr/n.removeprefix(prefix)).read_bytes() for n,b in original.items() if n.startswith(prefix) and n!=prefix+manifest)
for arm in ('exact','wide','crossover'):
    cp=list(stock);replacements={}
    classes=r/arm/'classes'
    for f in classes.rglob('*.class'):
        n=str(f.relative_to(classes));assert n.startswith(cprefix) and n in original
        if original[n]!=f.read_bytes():replacements[n]=f.read_bytes()
    if arm!='wide': replacements.update({prefix+manifest:new_manifest, prefix+name+'.metal':(rr/(name+'.metal')).read_bytes()})
    expected=original|replacements;out=pack/('dynamis-gpu-primitives-step19-'+arm+'.jar')
    with zipfile.ZipFile(jar) as old,zipfile.ZipFile(out,'w') as nw:
        for info in old.infolist():nw.writestr(info,replacements.get(info.filename,old.read(info)))
        for n in replacements.keys()-original.keys():nw.writestr(n,replacements[n],compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(out) as final:
        assert final.testzip() is None and {n:final.read(n) for n in final.namelist() if not n.endswith('/')}==expected
    out.chmod(0o444)
    diffs[arm]={n:sha(b) for n,b in replacements.items()}
    cp[3]=str(out)
    if arm=='crossover':overlay=cp
    else:
        arms[arm]=cp;repo=r/arm;rev=git(repo,'rev-parse','HEAD')
        assert git(repo,'rev-parse','HEAD^')==baseline
        assert not git(repo,'status','--porcelain','--untracked-files=no')
        patch=subprocess.check_output(['git','-C',str(repo),'diff','--binary',baseline,rev]);(r/(arm+'.patch')).write_bytes(patch)
        receipts[arm]={'repo':str(repo),'branch':git(repo,'branch','--show-current'),'base':baseline,'revision':rev,'patch_sha256':sha(patch)}
source=r/'crossover/dynamis-gpu-primitives/src/main/java/org/dynamisengine/gpu/primitives/AttentionF16.java'
write('provenance.json',dict(stock_gpu=baseline,stock_package='462d84c33600b37b9c41449fca85561351ff10b9',nnjava='2438b75a49ac6c545187199f0326e038a8f01665',sources=receipts,step18_primitives_sha=filehash(jar),shader_build=json.loads((r/'shader-build.json').read_text()),shader_log_sha256=filehash(r/'shader-build.log'),retained_manifest_keys=len(old_props)-1,stock_shader_files_verified=sum(n.startswith(prefix) and n!=prefix+manifest for n in original),baseline_entry_count=len(original),exact_shader_sha256=new_props[name+'.metal.sha256'],crossover_java_sha256=filehash(source),package_changes=diffs,ordinary_min_keys=32769,ordinary_max_keys=32896,overlay_min_keys=32768))
write('artifacts.json',{p:filehash(p) for cp in [*arms.values(),overlay] for p in cp});write('crossover.json',overlay);write('flags.json',{arm:[] for arm in arms});write('arms.json',arms)
print('Verified all candidate tuples:',{k:filehash(v[3]) for k,v in arms.items()})
