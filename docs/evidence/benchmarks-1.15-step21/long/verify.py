"""Recompute late-window effects from raw clock readings and rehash the model output captures."""
from collections import defaultdict
from itertools import combinations, product
from statistics import mean, median
import struct
import zipfile
from common import *
def verify_physical_pages(jvm):
    original=json.loads((jvm/'prefix-pages.txt').read_text())
    assert len(original)==512 and len(set(original))==512
    def page_digest(ids):
        return hashlib.sha256(struct.pack('<'+'i'*len(ids),*ids)).hexdigest()
    ph=page_digest(original)
    for row in rows(jvm/'maps.csv'):
        suffix=list(map(int,row['suffix_pages'].split(':')))
        assert len(suffix)==8 and len(set(original+suffix))==520
        assert ph==row['prefix_hash'] and page_digest(original+suffix)==row['end_hash']
    for row in rows(jvm/'capture-append.csv'):
        suffix=list(map(int,row['suffix_pages'].split(':')))
        assert len(suffix)==(int(row['call'])-1)//64+1
        assert page_digest(original+suffix)==row['map_hash'] and int(row['pages'])==len(original)+len(suffix)
def verify(scope):
    b=ROOT/'results'/scope
    result=read(b/'summary.json');coverage=0
    seed=read(ROOT/'schedule.json')[scope]
    refs={int(r['position']):r['sha256'] for r in rows(OLD/'results'/scope/'hashes.csv') if r['fork']=='1' and r['arm']=='stock'}
    expected_main={};independently=[];map_ledger=[]
    for f,src in enumerate(result['attempts'],1):
        d=Path(src);done=read(d/'complete.json')
        assert done['exit']==0
        for p,h in done['ledgers'].items():assert sha(d/p)==h,p
        t=rows(d/'tokens.csv');wall=rows(d/'timing.csv');tag={s['ticket']:s for s in seed[str(f)]}
        g=defaultdict(list)
        for r in t:g[r['ticket']].append((int(r['call']),int(r['wall_ns'])))
        for r in wall:
            ticket=r['ticket'];s=tag[ticket];tr=sorted(g[ticket])
            assert [x[0] for x in tr]==list(range(1,513))
            ns=[x[1]/1e6 for x in tr]
            for band,(start,end) in WINDOWS.items():expected_main[f,s['block'],s['kind'],s['arm'],band]=(int(r['total_ns'])/512e6 if band=='response' else mean(ns[start:end]))
        for v in rows(d/'hashes.csv'):
            pos=int(v['position']);jvm=d/'jvm';p=jvm/('prefix.f32' if pos==DEPTH-1 else v['ticket']+'/logits-'+str(pos)+'.f32')
            assert sha(p)==v['sha256'] and (v['identical']=='True')==(refs[pos]==v['sha256'])
            coverage+=1
        verify_physical_pages(d/'jvm')
        mapping=rows(d/'jvm/maps.csv')
        def tup(r):return (r['prefix_hash'],r['end_hash'],r['suffix_pages'])
        pairs=[(tup(x),tup(y)) for x,y in zip(mapping[::2],mapping[1::2])]
        matching=all(obs==pairs[0][1] for warm,obs in pairs)
        assert matching==read(d/'map-check.json')['matched'],scope
        map_ledger.append(dict(fork=f,matched=matching,timed_and_captures=len(pairs),prefix=pairs[0][1][0],suffix=pairs[0][1][2]))
    for band in WINDOWS:
        paired={};conds={};flat=[]
        for f,b in product((1,2),range(1,5)):
            vals={k:[expected_main[f,b,k,arm,band] for arm in ('A','B')] for k in ('real','sham')}
            a,bb=vals['real'];c,d=vals['sham'];paired[f,b]=[a-bb,c-d];flat.append((a,bb))
            s=next(s for s in seed[str(f)] if s['block']==b and s['kind']=='real')
            conds[f,b]=(s['pair_slot']==1)
        xs=list(paired.values());du=[a-b for a,b in xs];s=result['windows'][band];sh=result['sham'][band];net=result['real_minus_sham'][band]
        same=lambda a,b:abs(a-b)<1e-8
        assert same(mean(a for a,b in xs),s['mean_saved_ms']) and sum(a>0 for a,b in xs)==s['wins']
        assert same(mean(a for a,b in flat),s['stock_ms']) and same(mean(b for a,b in flat),s['exact_ms'])
        assert same(median(abs(b) for a,b in xs),sh['median_abs_ms']) and same(mean(du),net['net_mean_ms'])
        options=list(combinations(range(1,5),2))
        count=0
        for a,b in product(options,repeat=2):
            w=mean((x-y)*(1 if (((i in (a,b)[f-1])==conds[f,i])) else -1) for (f,i),(x,y) in paired.items())
            count+=w>=mean(du)-1e-12
        assert same(count/36,net['randomization_p'])
        independently.append(dict(fixture=scope,window=band,wins=s['wins'],saved_ms=s['mean_saved_ms'],stock_tps=s['stock_tps'],candidate_tps=s['exact_tps'],sham_abs_med=sh['median_abs_ms'],sham_signed=sh['signed_mean_ms'],adjusted_pair_mean=net['net_mean_ms'],adjusted_p=net['randomization_p']))
    return dict(scope=scope,checked=coverage,page_maps=map_ledger,verified=independently)
def confirm(scope):
    path=ROOT/'confirmations'/scope
    checked=[]
    if not path.exists():return checked
    for pr in sorted(path.glob('attempt-*/complete.json')):
        d=pr.parent;rc=read(pr)
        for p,h in rc['ledgers'].items():assert sha(d/p)==h,p
        n=0;s=read(d/'summary.json')
        for side in 'AB':verify_physical_pages(d/side)
        for v in rows(d/'hashes.csv'):
            f=d/('A' if v['arm']=='stock' else 'B')
            p=f/'prefix.f32' if int(v['position'])==DEPTH-1 else f/v['ticket']/('logits-'+v['position']+'.f32')
            assert sha(p)==v['sha256'] and (v['identical']=='True')==(v['sha256']==v['stock_sha256']);n+=1
        t=rows(d/'tokens.csv')
        for w,(start,stop) in WINDOWS.items():
            dr=[]
            for bi in range(1,5):
                if w=='response':
                    wi=[(v['arm'],int(v['total_ns'])/512e6) for v in rows(d/'timing.csv') if int(v['block'])==bi]
                else:
                    wi=[(arm,mean(int(v['wall_ns'])/1e6 for v in t if v['arm']==arm and int(v['block'])==bi and start<int(v['call'])<=stop)) for arm in 'AB']
                dr.append(dict(wi)['A']-dict(wi)['B'])
            assert abs(mean(dr)-s['windows'][w]['saved_ms'])<1e-8 and sum(v>0 for v in dr)==s['windows'][w]['wins']
        checked.append(dict(scope=scope,checked=n,accepted=s['accepted'],tail=s['windows']['129-512'],path=str(d)))
    return checked
def do():
    checked=[verify(s) for s in SCOPES]
    confirmed=[v for s in SCOPES for v in confirm(s)]
    save(ROOT/'verification.json',dict(primary=checked,confirmations=confirmed))
    allrows=[d for s in checked for d in s['verified']];write(ROOT/'recomputed.csv',allrows)
    out=['# Step 21 · Same-resident 32K decode','Two frozen prompts ran on the resident Llama 3.1 8B Instruct Q4_K_M model, each with two fresh JVMs. Every JVM supplied four real A/B and four blinded A/A pairs. The 32,768-token prefix was prepared once. Each 512-call response followed a same-arm 512-call warmup. The timings include public full-vocabulary readback. No native reference was retimed in these same-JVM controls. The archived Step 20 native comparisons apply to matching full-vector hashes.',
         '| Fixture and window | Stock ms/token | Exact ms/token | ms saved | Real wins | Sham median absolute ms | Real minus sham ms | One-sided randomization p |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for scope in SCOPES:
        s=read(ROOT/'results'/scope/'summary.json')
        for w in ('1-128','129-256','257-384','385-512','129-512','response'):
            o=s['windows'][w];a=s['sham'][w];z=s['real_minus_sham'][w]
            out.append(f"| {scope} {w} | {o['stock_ms']:.3f} | {o['exact_ms']:.3f} | {o['mean_saved_ms']:+.3f} | {o['wins']}/8 | {a['median_abs_ms']:.3f} | {z['net_mean_ms']:+.3f} | {z['randomization_p']:.3f} |")
    clauses=[]
    for scope in SCOPES:
        s=read(ROOT/'results'/scope/'summary.json')
        tail=s['windows']['129-512']
        failed=', '.join(k for k,v in s['gates'].items() if not v) or 'none'
        clauses.append(f"{scope}: admission {s['model_admission']}. Calls 129–512 saved {tail['fork_saved_ms'][0]:+.3f} and {tail['fork_saved_ms'][1]:+.3f} ms/token by JVM. Missed timing gates: {failed}. Matched {s['identical']}/{s['checked']} output captures to stock. Full physical prefix/suffix maps matched within each process: {s['matched_pages']}.")
    out+=['',*clauses,'','Unadjusted late caller time is the primary endpoint. The A/A comparisons are signed in the same planned orientation as the real pair in each block. Secondary real-minus-sham p-values enumerate the 36 real-first assignments preserving balance in the two process sets. Each check uses complete paired responses as units. Full-scope adoption also requires independent live dispatch receipts, clean-package timing confirmation on both prompts and conformance.']
    if confirmed:out+=['','## Fresh clean-package confirmations','',*[f"{x['scope']} {x['path'].rsplit('/',1)[-1]}: {x['tail']['saved_ms']:+.3f} ms/token over calls 129–512, {x['tail']['wins']}/4 wins, {x['checked']} rehashed vectors; accepted {x['accepted']}." for x in confirmed]]
    (ROOT/'findings.md').write_text('\n'.join(out)+'\n')
    dest=ROOT/'Step21-long-review.zip';tmp=dest.with_suffix('.zip.tmp')
    contents=[p for p in ROOT.rglob('*') if p.is_file() and p.suffix in {'.md','.csv','.json','.java','.py','.txt'} and not any(d.startswith('.') for d in p.relative_to(ROOT).parts) and p.name!='packet.json']
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        lines=[]
        for p in sorted(contents):
            n=str(p.relative_to(ROOT));z.write(p,n);lines.append(f'{sha(p)}  {n}\n')
        z.writestr('SHA256SUMS',''.join(lines))
    tmp.replace(dest)
    with zipfile.ZipFile(dest) as z:
        for ln in z.read('SHA256SUMS').decode().splitlines():
            h,n=ln.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h
    save(ROOT/'packet.json',dict(zip=str(dest),bytes=dest.stat().st_size,sha256=sha(dest),entries=len(contents),primary_vectors=sum(v['checked'] for v in checked),confirmation_vectors=sum(v['checked'] for v in confirmed)))
if __name__=='__main__':do()
