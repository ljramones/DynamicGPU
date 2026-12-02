"""Recompile the sealed control and candidate entry under the benchmark lock; verify unchanged resources and ABI."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import difflib
import hashlib
import json
import os
import re
import subprocess
import zipfile
from common import ROOT,read,write,sha,lockfd
r=ROOT;k=Path('/private/tmp/step20-kernels')
control=k/'candidate';modified=r/'source'
name='attn_decode_wave_128_full256';api='org/dynamisengine/gpu/primitives/kernels/';module=Path('dynamis-gpu-primitives/src')
resources=module/'main/resources'/api
def now():return datetime.now(timezone.utc).isoformat()
def props(s):
    return dict(line.split('=',1) for line in s.splitlines() if line and not line.startswith('#'))
def normalized(text):
    # Slang globally renumbers temporary and generated symbols if the earlier entry changes.
    ids={};counts=Counter()
    def bind(match):
        full=match.group();prefix=match.group(1)
        if full not in ids:ids[full]=prefix+str(counts[prefix]);counts[prefix]+=1
        return ids[full]
    return re.sub(r'\b(_S|[A-Za-z_]\w*?_)(?:\d+)\b',bind,text)
def parts(s):
    functions={}
    for ix in (0,1):
        start=s.index(f'void decodePartition_{ix}(');first=s.index('{',start);depth=1;end=first+1
        while depth:
            depth+=(s[end]=='{')-(s[end]=='}');end+=1
        functions[ix]=s[start:end]
    return functions
def runcheck(cmd,out,env=None):
    with Path(out).open('w') as f:
        p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
    if p.returncode:raise RuntimeError(f'{cmd[0]} exited {p.returncode}: {Path(out).read_text()[-1000:]}')
def make(attempt):
    fd=lockfd()
    stockpaths=read(k/'package/arms.json')['exact']
    oldpin=read(k/'package/artifacts.json')
    for p in stockpaths:assert sha(p)==oldpin[p]
    assert subprocess.check_output(['git','-C',str(control),'rev-parse','HEAD'],text=True).strip()=='d80143091475a2c4de9490684e01969718fa13bc'
    assert subprocess.check_output(['git','-C',str(modified),'status','--porcelain','--untracked-files=no'])==b''
    inputs=read(r/'source-pin.json')
    assert subprocess.check_output(['git','-C',str(modified),'rev-parse','HEAD'],text=True).strip()==inputs['commit']
    (attempt/'kernel.list').write_text(f'{name} {name}.slang {name}\n')
    compiler=Path('/private/tmp/step19-kernels/qualification/exact-rc/qualified-source/dynamis-gpu-shaders/target/classes')
    env=dict(os.environ,VULKAN_SDK=str(Path.home()/'VulkanSDK/1.4.341.0/macOS'))
    receipts=[];outputs={}
    for tag,repo in [('control',control),('literal64',modified)]:
        dst=attempt/tag;dst.mkdir()
        cmd=['java','-cp',str(compiler),'org.dynamisengine.gpu.shaders.ShaderBuild','--src',str(repo/module/'main/slang'),
             '--kernels',str(attempt/'kernel.list'),'--out',str(dst)]
        start=now();log=dst/'build.log'
        with log.open('w') as stream:p=subprocess.run(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(fd,))
        receipts.append(dict(tag=tag,cmd=cmd,start=start,end=now(),exit=p.returncode,log_sha256=sha(log)))
        write(attempt/'compiler.json',receipts)
        if p.returncode:raise RuntimeError(f'Slang build failed in {tag}: '+log.read_text()[-1200:])
        outputs[tag]=dst
    ctrl=outputs['control'];cand=outputs['literal64']
    base=Path(stockpaths[3]);mfile='kernels.properties'
    with zipfile.ZipFile(base) as jar:
        old=jar.read(api+mfile).decode();oldprops=props(old)
        for ty in ('spv','metal'):
            f=name+'.'+ty
            assert jar.read(api+f)==(ctrl/f).read_bytes()==(control/resources/f).read_bytes()
        stock_manifest=props((ctrl/mfile).read_text()); cand_manifest=props((cand/mfile).read_text())
        assert all(oldprops.get(k)==v for k,v in stock_manifest.items()),'Recompiled stock manifest mismatch'
        assert set(stock_manifest)==set(cand_manifest)
        changes=[k for k,v in cand_manifest.items() if stock_manifest[k]!=v]
        allowed={'source.sha256',name+'.spirv.sha256',name+'.metal.sha256'}
        assert set(changes)<=allowed and 'source.sha256' in changes,changes
        new=old
        for k in changes:
            before=k+'='+oldprops[k];after=k+'='+cand_manifest[k]
            assert new.count(before+'\n')==1;new=new.replace(before+'\n',after+'\n')
        text_a=(ctrl/(name+'.metal')).read_text();text_b=(cand/(name+'.metal')).read_text()
        f_a=parts(text_a);f_b=parts(text_b)
        tail_equal=normalized(f_a[1])==normalized(f_b[1])
        diff1=''.join(difflib.unified_diff(normalized(f_a[1]).splitlines(True),normalized(f_b[1]).splitlines(True),fromfile='stock-tail',tofile='candidate-tail'))
        (attempt/'tail.diff').write_text(diff1)
        (attempt/'full.diff').write_text(''.join(difflib.unified_diff(normalized(f_a[0]).splitlines(True),normalized(f_b[0]).splitlines(True),fromfile='stock-full',tofile='candidate-full')))
        def stats(s):
            return dict(runtime_page_div=len(re.findall(r'/\s*kernelContext_\d+->p_\d+->pageSize_\d+',s)),runtime_page_mod=len(re.findall(r'%\s*kernelContext_\d+->p_\d+->pageSize_\d+',s)),fma_calls=len(re.findall(r'\bfma\(',s)),exp_calls=len(re.findall(r'\bexp\(',s)),barriers=s.count('threadgroup_barrier'))
        offline=subprocess.run(['xcrun','--find','metal'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        comparison=dict(stock_msl_sha256=sha(ctrl/(name+'.metal')),candidate_msl_sha256=sha(cand/(name+'.metal')),
            msl_identical=text_a==text_b,normalized_msl_identical=normalized(text_a)==normalized(text_b),
            stock_spirv_sha256=sha(ctrl/(name+'.spv')),candidate_spirv_sha256=sha(cand/(name+'.spv')),changed_manifest_keys=changes,
            tail_equal=tail_equal,control_full=stats(f_a[0]),candidate_full=stats(f_b[0]),control_tail=stats(f_a[1]),candidate_tail=stats(f_b[1]),
            offline_metal_tool={'exit':offline.returncode,'message':offline.stdout.strip()})
        write(attempt/'compiler-comparison.json',comparison)
        if comparison['normalized_msl_identical']:return comparison
        from archive import test
        hardware=test(attempt,ctrl/(name+'.metal'),cand/(name+'.metal'))
        comparison['runtime_specialized_binary_archive']=hardware
        write(attempt/'compiler-comparison.json',comparison)
        if hardware['identical']:return comparison
        assert tail_equal, 'Generated tail differs beyond generated identifier enumeration; inspect tail.diff'
        assert comparison['control_full']['runtime_page_div']>0 and comparison['control_full']['runtime_page_mod']>0
        assert comparison['candidate_full']['runtime_page_div']==0 and comparison['candidate_full']['runtime_page_mod']==0
        for count in ('fma_calls','exp_calls','barriers'):assert comparison['control_full'][count]==comparison['candidate_full'][count],count
        newbytes={api+mfile:new.encode(),**{api+name+'.'+ext:(cand/(name+'.'+ext)).read_bytes() for ext in ['spv','metal']}}
        j=attempt/'literal64.jar'
        with zipfile.ZipFile(j,'w') as dest:
            for entry in jar.infolist():dest.writestr(entry,newbytes.get(entry.filename,jar.read(entry)))
        with zipfile.ZipFile(j) as dest:
            assert dest.testzip() is None
            changed=[n for n in jar.namelist() if jar.read(n)!=dest.read(n)]
            assert set(changed)<=set(newbytes)
        comparison['changed_jar_members']=changed
        write(attempt/'compiler-comparison.json',comparison)
    pkg=r/'package';pkg.mkdir(exist_ok=True)
    newcp=stockpaths.copy();newcp[3]=str(j)
    write(pkg/'arms.json',{'stock':stockpaths,'exact':newcp})
    write(pkg/'artifacts.json',{p:sha(p) for p in set(stockpaths+newcp)})
    write(pkg/'provenance.json',dict(source=inputs,build=receipts,comparison=comparison))
    write(pkg/'ready.json',dict(arms_sha256=sha(pkg/'arms.json'),artifacts_sha256=sha(pkg/'artifacts.json'),provenance_sha256=sha(pkg/'provenance.json')))
    return comparison
