"""Verify raw recorded FP32 partials and full public recordings at Step 20 seams."""
import subprocess
from common import *
fd=lockfd();check_tools();arms=packages();out=attempt('replay')
regression='org.dynamisengine.gpu.primitives.Step19ReplayMain'
extra=read(ROOT/'testcp.json')
with (out/'raw-mutation.log').open('w') as log:
    subprocess.run(['java','--enable-native-access=ALL-UNNAMED','-cp',':'.join([str(ROOT/'classes'),*arms['exact'],*extra]),regression],stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,),check=True)
allrows=[]
for layout in ['linear','fragmented']:
    folder=out/layout;folder.mkdir()
    for arm in ['stock','exact']:
        dest=folder/arm;dest.mkdir()
        with (dest/'engine.log').open('w') as log:
            subprocess.run(java(arms[arm],dest,1,layout,arm,'replay'),stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,),check=True)
        part=rows(dest/'replay.csv');assert len(part)==14 and all(int(x['changed_fp16'])==0 for x in part)
        allrows.extend(part)
    a,b=[rows(folder/arm/'replay.csv') for arm in ['stock','exact']]
    assert all((x['output_sha256'],x['visible_keys'])==(y['output_sha256'],y['visible_keys']) for x,y in zip(a,b,strict=True))
save(out/'replay.csv',allrows)
summary=dict(status='pass',attempt=str(out),public_replay_comparisons=len(allrows),fp16_values=len(allrows)*4096,cross_package_pairs=len(allrows)//2,raw_replay_mutations=8,package=read(ROOT/'package/ready.json'))
write(out/'summary.json',summary);write(out.parent/'summary.json',summary)
