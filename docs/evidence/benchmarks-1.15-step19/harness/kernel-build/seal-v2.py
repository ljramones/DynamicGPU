"""Freeze both final experimental packages and compare each new shader byte/ABI with the independent single-entry compile."""
from pathlib import Path
import json,os,hashlib,zipfile,subprocess,stat
r=Path(__file__).resolve().parent; dest=r/'v2'; dest.mkdir(exist_ok=True)
prefix='org/dynamisengine/gpu/primitives/kernels/'
name='attn_decode_wave_128_full256'
names=[name+'.metal',name+'.spv','kernels.properties']; resource=Path('dynamis-gpu-primitives/src/main/resources')/prefix
repo=r/'replay-exact'
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(path):return sha(Path(path).read_bytes())
def props(raw):return dict(line.split('=',1) for line in raw.decode().splitlines() if line and not line.startswith('#'))
def write(f,v):
    p=dest/(f+'.tmp');p.write_text(json.dumps(v,indent=2)+'\n');p.replace(dest/f)
def git(*args):return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
v1=json.loads((r/'provenance.json').read_text());v1sha=json.loads((r/'artifacts.json').read_text())
control=json.loads((r/'arms.json').read_text());overlay=json.loads((r/'crossover.json').read_text())
full=json.loads((r/'final-build.json').read_text());assert full['exit']==0
assert all(digest(path)==h for path,h in v1sha.items())
bundle=(repo/resource)
for f in names[:-1]:
    assert (bundle/f).read_bytes()==(r/'replay-both'/f).read_bytes()
sp=props((r/'replay-both/kernels.properties').read_bytes());fp=props((bundle/'kernels.properties').read_bytes())
assert all(fp[key]==v for key,v in sp.items())
assert fp[name+'.spirv.sha256']==digest(bundle/names[1])
assert fp[name+'.metal.sha256']==digest(bundle/names[0])
replacement={prefix+n:(bundle/n).read_bytes() for n in names}
with zipfile.ZipFile(control['stock'][3]) as z:
    stock={k:z.read(k) for k in z.namelist() if k.startswith(prefix) and not k.endswith('/')}
assert all((bundle/Path(k).name).read_bytes()==b for k,b in stock.items() if k!=prefix+'kernels.properties')
old=props(stock[prefix+'kernels.properties'])
assert all(fp[k]==v for k,v in old.items() if k!='source.sha256')
assert fp.keys()-old.keys()=={k for k in sp if k.startswith(name+'.')}
def upgrade(arm,cp):
    cp=cp.copy();orig=cp[3];jr=dest/('dynamis-gpu-primitives-step19-'+arm+'-v2.jar')
    with zipfile.ZipFile(orig) as old,zipfile.ZipFile(jr,'w') as new:
        for info in old.infolist():new.writestr(info,replacement.get(info.filename,old.read(info)))
        for n in replacement.keys()-old.namelist():new.writestr(n,replacement[n],compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(orig) as old,zipfile.ZipFile(jr) as new:
        assert all(new.read(n)==replacement.get(n,old.read(n)) for n in old.namelist())
        assert set(new.namelist())-set(old.namelist())=={prefix+names[1]}
        assert new.testzip() is None
    jr.chmod(0o444);cp[3]=str(jr);return cp
arms={**control,'exact':upgrade('exact',control['exact'])}; overlay=upgrade('crossover',overlay)
base=v1['stock_gpu'];revision=git('rev-parse','HEAD')
assert not git('status','--porcelain','--untracked-files=no')
assert git('ls-files',str(resource/names[1]))
assert git('show',revision+':'+str(resource/'kernels.properties')).encode().strip()==(bundle/'kernels.properties').read_bytes().strip()
assert subprocess.check_output(['git','-C',str(repo),'show',revision+':'+str(resource/names[1])])==(bundle/names[1]).read_bytes()
patch=subprocess.check_output(['git','-C',str(repo),'diff','--binary',base,revision]);(dest/'exact.patch').write_bytes(patch)
receipt={'repo':str(repo),'branch':git('branch','--show-current'),'base':base,'revision':revision,'patch_sha256':sha(patch)}
meta={'stock_gpu':base,'stock_package':v1['stock_package'],'nnjava':v1['nnjava'],
      'sources':{'exact':receipt,'wide':v1['sources']['wide']},'crossover_java_sha256':v1['crossover_java_sha256'],
      'ordinary_min_keys':32769,'ordinary_max_keys':32896,'overlay_min_keys':32768,
      'shader_build':full,'full_rebuild_log_sha256':digest(r/'final-build.log'),
      'step18_primitives_sha':digest(arms['stock'][3]),'exact_shader_sha256':sp[name+'.metal.sha256'],
      'exact_spirv_sha256':sp[name+'.spirv.sha256'],'source_sha256':sp['source.sha256'],'old_shader_files_verified':len(stock)-1,
      'retained_manifest_keys':len(old)-1,'verified_independent_single_entry_compile':True,'full_replay_guard':True,
      'guard_description':'single sequence, one query, 32/8 heads, D128, page64, no lengths, causal, actual splitKeys 256, completely visible partition. Otherwise ordinary generic math.',
      'normal_java_sha256':v1['package_changes']['exact']['org/dynamisengine/gpu/primitives/AttentionF16.class'],
      'abi_file':'abi.log','replay_regression':'MetalAttentionTest#mutatedFullPartitionRecordingMatchesOrdinaryDecode'}
write('flags.json',{nm:[] for nm in arms});write('artifacts.json',{p:digest(p) for cp in [*arms.values(),overlay] for p in cp})
write('crossover.json',overlay);write('provenance.json',meta);write('arms.json',arms)
(r/'replay-provenance.json').write_text(json.dumps({'sources':{'replay-exact':receipt}},indent=2)+'\n')
result=subprocess.run(['python3','-B',r/'replay-smoke.py','abi'],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(dest/'abi.log').write_text(result.stdout); print(result.stdout,flush=True)
result.check_returncode()
# Written last as ready marker after the CPU ABI tests on each packaged classpath.
write('ready.json',{'arms_sha256':digest(dest/'arms.json'),'abi_sha256':digest(dest/'abi.log'),'artifacts_sha256':digest(dest/'artifacts.json'),'candidate_revision':revision})
print(json.dumps({arm:digest(cp[3]) for arm,cp in arms.items()}),flush=True)
