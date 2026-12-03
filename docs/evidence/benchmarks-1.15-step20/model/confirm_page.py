"""Confirm the chosen ordinary package with independent paired continuously advancing responses."""
import argparse,os,sys,tempfile
from collections import defaultdict
from contextlib import ExitStack
import zipfile
from pathlib import Path
from statistics import mean
from run import Engine,MODEL,NAMES,OUT,SCOPES,R,F,K,now,note,rows,dump,write,read,sha,send,verify_pins,verify_origins
SCREEN=Path('/private/tmp/step20-page/result.json')
SELECTED=Path('/private/tmp/step20/results/selection.json')
def java_equal(base,candidate):
    with zipfile.ZipFile(base) as x,zipfile.ZipFile(candidate) as y:
        names=set(x.namelist())|set(y.namelist())
        different=[n for n in sorted(names) if n not in x.namelist() or n not in y.namelist() or x.read(n)!=y.read(n)]
        assert different and all(n.endswith(('.metal','.spv','kernels.properties')) for n in different),different
        assert any(n.endswith('attn_decode_wave_128_full256.metal') for n in different),different
        return different
def confirm(scope,pkg):
    verify_pins()
    seal=read(R/'page-confirmation-seal.json')
    for f,h in seal.items():assert sha(f)==h,f
    pkg=pkg.resolve()
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']);lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd),lock.stat())
    screen=read(SCREEN)
    selection=read(SELECTED)
    if screen.get('status')!='complete' or screen.get('screen_pass') is not True:raise RuntimeError('Isolated screen did not pass')
    if not all(screen['model_admission'].get(s) for s in ('legacy32','independent32')):raise RuntimeError('Missing 32K model admissions')
    if not selection['adopt32'] or (scope=='seam24' and not selection['adopt24']):raise RuntimeError('Selected production range excludes requested scope')
    base=Path(selection['selected_package']).resolve()
    for scope0 in ['legacy32','independent32']+(['seam24'] if selection['adopt24'] else []):
        verified=read(R/'confirmations'/scope0/'summary.json')
        assert verified['accepted'] and verified['inputs']['package']==sha(base/'provenance.json'),scope0
    prior=rows(OUT/scope/'hashes.csv'); gate_hash=sha(OUT/scope/'summary.json')
    expected={(x['arm'],int(x['position'])):x['sha256'] for x in prior if x['fork']=='1'}
    cp=read(pkg/'arms.json');pins=read(pkg/'artifacts.json');assert set(cp)=={'stock','exact'}
    for a,arm in cp.items():
        assert len(arm)==6
        for i,f in enumerate(arm):
            assert pins[f]==sha(f)
            if a=='stock' or i!=3:assert sha(f)==sha(read(base/'arms.json')['exact'][i])
    differences=java_equal(cp['stock'][3],cp['exact'][3])
    meta=read(F/'fixtures.json')[scope];depth,n=meta['depth'],meta['steps']
    conf=dict(stage=scope,protocol_sha=sha(R/'page-protocol.md'),screen_receipt_sha256=sha(SCREEN),production_selection_sha256=sha(SELECTED),production_source=sha(base/'provenance.json'),changed_resources=differences,controller_sha=sha(Path(__file__)),model_gate_sha256=gate_hash,
        cp=cp,package=sha(pkg/'provenance.json'),artifacts_sha256=sha(pkg/'artifacts.json'),initial_v2_hashes=sha(OUT/scope/'hashes.csv'))
    out=R/'page-confirmations'/scope;out.mkdir(parents=True,exist_ok=True)
    for p in sorted(out.glob('attempt-*/summary.json')):
        s=read(p)
        if s['inputs']==conf and all(sha(p.parent/f)==h for f,h in s['ledgers'].items()):dump(out/'summary.json',s);return
    d=out/f'attempt-{1+len(list(out.glob("attempt-*")))}';d.mkdir()
    ts=[];tr=[];hs=[];ps=[];order=['AB','BA','BA','AB']
    if scope=='independent32':order=[x[::-1] for x in order]
    windows=[('response',0,n),('1-128',0,128)]
    if n==512:windows += [('129-512',128,512),('129-256',128,256),('257-384',256,384),('385-512',384,512)]
    dump(d/'inputs.json',conf)
    try:
        with ExitStack() as stack:
            es={};deltas=defaultdict(dict)
            for arm in (['exact','stock'] if scope!='independent32' else ['stock','exact']):
                dd=d/arm;dd.mkdir();cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',':'.join([str(R/'classes'),*cp[arm]]),'Resident20',MODEL,F/(scope+'.csv'),dd,depth,n]
                dump(dd/'command.json',list(map(str,cmd)));note(scope,'confirm loading',arm)
                e=Engine(stack,cmd,dd/'engine.log',fd);es[arm]=e;verify_origins(dd,cp[arm]);send(e,'capture',n)
                for pos in range(depth-1,depth+n):
                    f=dd/f'logits-{pos}.f32';assert f.stat().st_size==128256*4
                    h=sha(f);s0=expected['stock',pos];e0=expected['exact',pos]
                    hs.append(dict(arm=arm,position=pos,visible_keys=pos+1,sha256=h,prior_stock_sha256=s0,prior_exact_sha256=e0,identical=(s0==e0==h)))
                write(d/'hashes.csv',hs)
            for b,g in enumerate(order,1):
                for slot,code in enumerate(g,1):
                    arm=NAMES[code];send(es[arm],'warm',n);t0=now();total,*ns=send(es[arm],'bench',n)
                    ts.extend(dict(block=b,slot=slot,arm=arm,call=i+1,visible_keys=depth+i+1,wall_ns=v) for i,v in enumerate(ns))
                    tr.append(dict(block=b,slot=slot,arm=arm,start=t0,end=now(),total_ns=total,steps=n))
                    for band,start,stop in windows:
                        v=(total/n if band=='response' else mean(ns[start:stop]))/1e6
                        deltas[b,band][arm]=v
                for band,_,_ in windows:
                    m=deltas[b,band]; ps.append(dict(block=b,order=g,window=band,stock_ms=m['stock'],exact_ms=m['exact'],saved_ms=m['stock']-m['exact']))
                write(d/'trajectories.csv',tr);write(d/'tokens.csv',ts);write(d/'pairs.csv',ps)
                note(scope,'confirmation pair',b,ps[-1])
        assert all(e.proc.returncode==0 for e in es.values())
        info={}
        for band,_,_ in windows:
            rr=[x for x in ps if x['window']==band];assert len(rr)==4
            info[band]=dict(wins=sum(x['saved_ms']>0 for x in rr),saved_ms=mean(x['saved_ms'] for x in rr))
        x=info['response'];speed=x['wins']>=3 and x['saved_ms']>0
        speed=speed and all(info[w]['saved_ms']>0 for w in (['1-128','129-256','257-384','385-512'] if n==512 else ['1-128']))
        ok=all(row['identical'] for row in hs)
        summ=dict(inputs=conf,attempt=str(d),windows=info,accuracy_pass=ok,identical=sum(row['identical'] for row in hs),vectors=len(hs),timing_pass=speed,accepted=ok and speed,
                  ledgers={f.name:sha(f) for f in d.glob('*.csv')})
        dump(d/'summary.json',summ);dump(out/'summary.json',summ);note(scope,'confirmed',summ['accepted'])
    except Exception as ex:dump(d/'failure.json',dict(error=str(ex),when=now()));raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scope',choices=SCOPES);p.add_argument('--package',type=Path,default=SCREEN.parent/'package');args=p.parse_args();confirm(args.scope,args.package)
