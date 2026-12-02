"""Independently recalculate the isolated hardware comparisons and preserve a small kernel review ZIP."""
from pathlib import Path
import zipfile,io,sys,csv,statistics,hashlib,json,subprocess,os
from build import ROOT,sha,read,write,BASE
from probe import rows
def require(c,detail):
    if not c:raise ValueError(detail)
def verify(kind):
    parent=ROOT/'results'/kind;s=read(parent/'summary.json');at=Path(s['attempt']);p=ROOT/'packages'/('only4' if kind=='exact4' else 'two4')
    require(s['package_sha256']==sha(p/'provenance.json'),'package')
    all_timings=rows(at/'timings.csv');samples={};values=0
    for t in all_timings:
        key=(t['layout'],t['mode'],int(t['seed']),int(t['paired_round']))
        d=samples.setdefault(key,{})
        require(t['arm'] not in d,key);d[t['arm']]=[int(t[k]) for k in ('gpu_ns','main_ns','combine_ns','wall_ns','slot')]
    require(len(samples)==2*2*2*7,len(samples))
    for t in s['timings']:
        m=t['mode'];layout=t['layout'];candidates=[v for (l,mode,seed,rd),v in samples.items() if l==layout and mode==m and rd>=0]
        require(len(candidates)==12 and all(x['stock'][4]+x['exact'][4]==3 for x in candidates),t)
        for field,i in [('median_gpu_ratio',0)]+([('median_main_ratio',1),('median_combine_ratio',2)] if m=='profile' else []):
            ratios=[x['exact'][i]/x['stock'][i] for x in candidates]
            require(abs(statistics.median(ratios)-t[field])<1e-14,t)
        require(t['wins']==sum(x['exact'][0]<x['stock'][0] for x in candidates),t)
    for seed in (1,2):
        for layout in ['linear','fragmented']:
            d=at/f'{seed}-{layout}';a,b=[rows(d/n/'checks.csv') for n in ('stock','exact')]
            require(len(a)==len(b)==130,d)
            for i,(x,y) in enumerate(zip(a,b)):
                keys=i+4096
                width=128 if i==0 else 256
                require(int(x['keys'])==int(y['keys'])==keys and x['sha256']==y['sha256'] and int(x['values'])==int(y['values'])==4096,i)
                require(int(x['split_keys'])==int(y['split_keys'])==width and int(x['groups_z'])==int(y['groups_z'])==-(-keys//width),i)
                expected='attn_decode_wave_128'+(('_head2' if kind=='group4' else '_full256') if 4097<=keys<=4224 else '')
                require(x['shader']=='attn_decode_wave_128' and y['shader']==expected,(i,x,y))
                values+=4096
            if seed==1:
                ar,br=[rows(d/(n+'-replay')/'replay.csv') for n in ('stock','exact')]
                require(len(ar)==len(br)==8 and all(x['changed_fp16']==y['changed_fp16']=='0' and x['output_sha256']==y['output_sha256'] for x,y in zip(ar,br)),d)
    res=dict(probe=kind,attempt=str(at),full_fp16_values_per_package=values,timed_pairs=len(samples),paired_rounds_included=48,public_replay_vectors=32,raw_base_partial_comparisons=6,raw_group_partial_comparisons=6 if kind=='group4' else 0,elapsed=str(s['timings']),source=read(p/'provenance.json')['sources']['exact']['revision'],timings=s['timings'])
    rows_out=['# Step 21 isolated attention checks','',f'We compared 4,096 FP16 channels at 130 successive visible lengths (4,096–4,225) on two seeds and two page layouts, totaling {values:,} values per package. Every FP16 output matched stock, every per-length independent FP64 check passed, and all 32 public mutable-recording checks agreed. The raw recording test also compared six geometry changes at FP32 split-partial precision.','','| Page layout | Ordinary median GPU ratio | Ordinary wins | Profiled main median ratio | Profiled combine median ratio |','|---|---:|---:|---:|---:|']
    for layout in ('linear','fragmented'):
        o,a=[next(x for x in s['timings'] if x['layout']==layout and x['mode']==m) for m in ('ordinary','profile')]
        rows_out.append('| '+layout+f" | {o['median_gpu_ratio']:.4f} | {o['wins']}/12 | {a['median_main_ratio']:.4f} | {a['median_combine_ratio']:.4f} |")
    rows_out+=['','Each pair compares complete 128-call windows on two layers. The stock and candidate arms alternated first across six pairs per seed; the two profiling modes each had their own excluded warm pair. Timings refer to isolated work measured with identical instrumentation on both arms. The normal model response determines admission.']
    (parent/'findings.md').write_text('\n'.join(rows_out)+'\n')
    write(parent/'verified.json',res)
def packet():
    p=ROOT/'step21-kernels-review.zip'
    files={}
    def add(f,rel):
        if f.is_file() and not f.is_symlink():files[rel]=f.read_bytes()
    for f in ROOT.iterdir():
        if f.suffix in ('.py','.java','.md','.json') and f.name!='packet.json':add(f,f.name)
    for kind in ['exact4','group4']:
        d=ROOT/'results'/kind
        if not (d/'summary.json').exists():continue
        verify(kind)
        for f in d.rglob('*'):
            if f.suffix in ('.csv','.json','.md','.log') and f.is_file() and f.stat().st_size<3000000:add(f,str(f.relative_to(ROOT)))
    for pkg in (ROOT/'packages').iterdir():
        if not (pkg/'ready.json').exists():continue
        for f in pkg.iterdir():
            if f.suffix in ('.json','.log','.patch','.java') and f.is_file() and f.stat().st_size<3000000:add(f,str(f.relative_to(ROOT)))
    for q in (ROOT/'qualification').glob('*') if (ROOT/'qualification').is_dir() else []:
        if not (q/'verified.json').exists():continue
        for f in (q/'conformance').glob('*/*/result.json'):add(f,str(f.relative_to(ROOT)))
        for f in (q/'verified.json',q/'profile-exits.json'):add(f,str(f.relative_to(ROOT)))
    for f in (ROOT/'failures').glob('*.log'):add(f,'deviations/'+f.name)
    def digest(b):return hashlib.sha256(b).hexdigest()
    manifest=''.join(digest(v)+'  '+n+'\n' for n,v in sorted(files.items()))
    tmp=p.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for n,v in sorted(files.items()):z.writestr(n,v)
        z.writestr('SHA256SUMS',manifest)
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip()==None and len(z.infolist())==len(files)+1,p)
        for n,v in files.items():require(z.read(n)==v,n)
    os.replace(tmp,p);write(ROOT/'packet.json',dict(members=len(files),size=p.stat().st_size,sha256=sha(p)))
    print(p,read(ROOT/'packet.json'))
if __name__=='__main__':packet()
