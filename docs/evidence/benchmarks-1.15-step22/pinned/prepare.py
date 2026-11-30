from common import *
from collections import Counter
import subprocess
import shutil
import zipfile
oldmodel=Path('/private/tmp/nnjava-step10-runs-20261127/optimized-duel-1/classes')
gpu=Path('/private/tmp/dynamisgpu-step10-integrated-20261127')
history='/private/tmp/nnjava-step10-candidate-20261127'
oldcp=[oldmodel]+[gpu/f'dynamis-gpu-{m}/target/classes' for m in ('api','metal','primitives')]
cp21=read('/private/tmp/step21-kernels/packages/both/arms.json')['exact']
m2=Path.home()/'.m2/repository/org/dynamisengine'
oldcp.extend(m2/f'vectrix-{m}'/'4.0.0'/f'vectrix-{m}-4.0.0.jar' for m in ('ml','core'))
packed=R/'history-jars';packed.mkdir(exist_ok=True)
cp10=[];tree=[]
for i,entry in enumerate(oldcp):
    if entry.is_file():cp10.append(str(entry));continue
    jar=packed/f'{i}-{["model","api","metal","primitives"][i]}.jar'
    with zipfile.ZipFile(jar,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(entry.rglob('*')):
            if not f.is_file():continue
            name=f.relative_to(entry).as_posix()
            tree.append(dict(origin=str(f),member=name,sha256=sha(f),container=jar.name))
            z.writestr(zipfile.ZipInfo(name,(2026,11,27,0,0,0)),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    cp10.append(str(jar))
write(R/'historical-members.csv',tree)
compile10=['javac','--release','25','-cp',':'.join(cp10),'-d',str(R/'classes10'),str(R/'Legacy22.java')]
compile21=['javac','--release','25','-cp',':'.join(cp21),'-d',str(R/'classes21'),str(R/'Resident20.java')]
for cmd in [compile10,compile21]:subprocess.run(cmd,check=True)
assert sha(R/'classes21/Resident20.class')==sha('/private/tmp/step20-model/classes/Resident20.class')
for a in ('A','B','C'):
    for case,orders in ORDERS.items():
        assert len(set(orders))==6 and [sum(o[j]==a for o in orders) for j in range(3)]==[2]*3
src=read('/private/tmp/step21-short/fixtures/source.json')
native_libs= {Path('/opt/homebrew/opt/llama.cpp/lib/libllama.dylib'):src['libllama.dylib_sha256'],Path('/opt/homebrew/opt/ggml/libexec/libggml-metal.so'):src['libggml-metal.so_sha256']}
assert all(sha(p)==h for p,h in native_libs.items())
for f,h in read('/private/tmp/step21-kernels/packages/both/artifacts.json').items():assert sha(f)==h
n10=Path('/private/tmp/nnjava-step10-runs-20261127/candidate-1/nnjava')
for scope,(depth,steps) in CASES.items():
    source=Path('/private/tmp/step21-short/fixtures/frozen-4096.csv') if scope=='short4' else Path('/private/tmp/step20-model/results')/scope/'hashes.csv'
    records=items(source)
    expected={(r['arm'],int(r['position'])):r['sha256'] for r in records if r['arm'] in ['stock','native'] and r['fork']=='1'}
    assert len(expected)==2*(steps+1)
    table=[]
    for p in range(depth-1,depth+steps):
        prior=n10/f'logits-{p}.f32'
        table.append(dict(position=p,step21=expected['stock',p],native=expected['native',p],step10=sha(prior) if scope=='short4' and prior.is_file() else ''))
    write(FIX/f'{scope}-hashes.csv',table)
    raw=items(FIX/f'{scope}.csv')
    assert len(raw)==depth+steps and [int(r['position']) for r in raw]==list(range(depth+steps))
    assert sha(FIX/f'{scope}.csv')==({'short4':src['tokens.csv_sha256']}|{k:v['sha256'] for k,v in read('/private/tmp/step20-model/fixtures/fixtures.json').items() if isinstance(v,dict) and 'sha256' in v})[scope]
info=dict(step10_checkpoint_revision=subprocess.check_output(['git','-C',history,'rev-parse','HEAD'],text=True).strip(),step10_gpu_revision=subprocess.check_output(['git','-C',gpu,'rev-parse','HEAD'],text=True).strip(),llama_cpp_revision=src['llama_cpp_revision'],step21_gpu_revision='102dea77528b16c2d7e69235a6b7fa4507eeec62',cp10=cp10,cp21=cp21,model=str(MODEL),compile_commands=[compile10,compile21],native=str(NATIVE))
save(R/'origins.json',info)
pinned=[*map(Path,cp10),*map(Path,cp21),*native_libs,THERMAL,NATIVE,Path('/private/tmp/step20-model/build/native.cpp'),Path('/private/tmp/step21-kernels/packages/both/artifacts.json'),*FIX.iterdir(),R/'classes21/Resident20.class',*list((R/'classes10').rglob('*.class')),*list((R/'support').glob('*.py')),*[R/s for s in ('protocol.md','common.py','Legacy22.java','Resident20.java','origins.json','historical-members.csv','prepare.py','run.py','score.cpp','score')]]
hashes={str(p):sha(p) for p in pinned}
assert hashes[str(NATIVE)]==read('/private/tmp/step20-model/build/build.json')['files'][str(NATIVE)]
modelsha=sha(MODEL);assert modelsha==src['checkpoint_sha256']
save(R/'ready.json',dict(utc=now(),model_sha256=modelsha,model_stat=[MODEL.stat().st_size,MODEL.stat().st_mtime_ns],pins=hashes,open_orders=OPENS,orders=ORDERS))
