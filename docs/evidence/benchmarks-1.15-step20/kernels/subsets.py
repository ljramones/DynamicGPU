"""Build frozen one-range candidates with the same selectors and classpath as the combined campaign."""
from pathlib import Path
import shutil
import subprocess
import sys
import json
r=Path(__file__).resolve().parent
base='3cfeabf0cd3150154c2de06ff394d6712ed7c849'
ranges={
  'only24':('&& ((s.keys() >= 24_575 && s.keys() <= 24_702) || (s.keys() >= 32_769 && s.keys() <= 32_896));',
        '24_574, 24_703, 32_768, 32_897, 33_024, 33_025, 33_280, 33_281',
        '24_575, 24_576, 24_577, 24_702, 32_769, 32_896'),
  'only32':('&& s.keys() >= 32_769 && s.keys() <= 33_280;',
        '24_574, 24_575, 24_576, 24_577, 24_702, 24_703, 32_768, 33_281',
        '32_769, 32_896, 32_897, 33_024, 33_025, 33_280')}
for name,(pred,ordinary,exact) in ranges.items():
    loc=r/'subsets'/name;loc.mkdir(parents=True,exist_ok=True)
    repo=loc/'candidate'
    if (loc/'package/ready.json').is_file():continue
    if not repo.exists():
        subprocess.run(['git','clone','--quiet','--no-local',str(r/'candidate'),str(repo)],check=True)
        subprocess.run(['git','-C',str(repo),'switch','--quiet','-c','perf/step20-'+name,base],check=True)
    java=Path('dynamis-gpu-primitives/src/main/java/org/dynamisengine/gpu/primitives/AttentionF16.java')
    test=Path('dynamis-gpu-primitives/src/test/java/org/dynamisengine/gpu/primitives/DecodePipelineFallbackTest.java')
    old='&& ((s.keys() >= 24_575 && s.keys() <= 24_702) || (s.keys() >= 32_769 && s.keys() <= 33_280));'
    text=(r/'candidate'/java).read_text();assert text.count(old)==1
    (repo/java).write_text(text.replace(old,pred))
    a,b='24_574, 24_703, 32_768, 33_281','24_575, 24_576, 24_577, 24_702, 32_769, 32_896, 32_897, 33_024, 33_025, 33_280'
    text=(r/'candidate'/test).read_text();assert text.count(a)==1 and text.count(b)==1
    (repo/test).write_text(text.replace(a,'ORDINARY_WINDOWS').replace(b,exact).replace('ORDINARY_WINDOWS',ordinary))
    subprocess.run(['git','-C',str(repo),'add',str(java),str(test)],check=True)
    if subprocess.run(['git','-C',str(repo),'diff','--cached','--quiet']).returncode:
        subprocess.run(['git','-C',str(repo),'commit','--quiet','-m','Limit the exact decode range extension to '+('24K' if name=='only24' else '32K')],check=True)
    package=loc/'package';package.mkdir(exist_ok=True)
    for f in ['Step19AbiSmoke.java','RouteMain.java']:shutil.copy2(r/'package'/f,package/f)
    for f in ['build.py','qualify.py']:shutil.copy2(r/f,loc/f)
    subprocess.run([sys.executable,'-B',str(loc/'build.py')],check=True,stdout=(loc/'build.log').open('w'))
    print(name,json.loads((package/'provenance.json').read_text())['sources']['exact']['revision'],flush=True)
