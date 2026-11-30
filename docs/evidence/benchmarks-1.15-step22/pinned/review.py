"""Recompute reported timings, all-window scores, release a compact package, and hash raw vectors."""
from collections import Counter,defaultdict
import io
import itertools
from statistics import mean
import zipfile
from common import *

def prepare():
    scopes={};capture_digests={};all_files=[];rows_window=[];rows_pair=[]
    for lib,h in read(R/'native-linkage.json')['libraries'].items():assert sha(lib)==h
    for scope,(depth,steps) in CASES.items():
        s=read(R/'results'/scope/'summary.json')
        if s['seal']!=sha(R/'ready.json') or not s['complete']:raise ValueError('Incomplete sealed scope '+scope)
        d=Path(s['attempt'])
        for f,h in s['ledgers'].items():assert sha(d/f)==h
        ledger=items(d/'trajectories.csv');tokens=items(d/'tokens.csv')
        scores=s['scores'];by_arm=set(row['arm'] for row in ledger)
        assert len(ledger)==6*len(by_arm) and len(tokens)==6*len(by_arm)*steps
        for block in range(1,7):
            observed=''.join(next(k for k,v in ROLES.items() if v==r['arm']) for r in ledger if int(r['block'])==block)
            assert observed==''.join(k for k in ORDERS[scope][block-1] if ROLES[k] in by_arm)
        per_arm={}
        for arm in by_arm:
            ns=[int(x['total_ns']) for x in ledger if x['arm']==arm]
            ms=sum(ns)/sum(steps for _ in ns)/1e6
            actual=s['timing']['response']['arms'][arm]
            assert abs(ms-actual['ms_token'])<1e-10 and abs(1000/ms-actual['tok_s'])<1e-10
            per_arm[arm]=ms
        for w,start,stop in [('whole',1,steps),*((f'{i}-{i+127}',i,i+127) for i in range(1,steps+1,128))]:
            means={}
            for arm in by_arm:
                ns=[int(r['total_ns']) for r in ledger if r['arm']==arm] if w=='whole' else [sum(int(r['wall_ns']) for r in tokens if int(r['block'])==b and r['arm']==arm and start<=int(r['call'])<=stop) for b in range(1,7)]
                means[arm]=[n/(stop-start+1)/1e6 for n in ns]
                rows_window.append(dict(scope=scope,window=w,arm=arm,mean_ms_token=mean(means[arm]),tok_s=1000/mean(means[arm]),trajectories=len(ns),window_tokens=stop-start+1))
            for b in range(6):
                for a,c in itertools.combinations(['step10','step21','native'],2):
                    if a in by_arm and c in by_arm:rows_pair.append(dict(scope=scope,window=w,order=ORDERS[scope][b],block=b+1,comparison=a+'-minus-'+c,ms_token_saved=means[a][b]-means[c][b]))
        hs=items(d/'hashes.csv')
        lookup={(str(v['arm']),int(v['position'])):v['sha256'] for v in hs}
        if 'step10' in by_arm:
            s['step10_step21_identical']=sum(lookup['step10',i]==lookup['step21',i] for i in range(depth-1,depth+steps))
        for row in hs:
            f=d/row['arm']/f"logits-{row['position']}.f32"
            assert f.stat().st_size==128256*4 and sha(f)==row['sha256']
            capture_digests[str(f.relative_to(R))]=row['sha256']
        for arm in ('step10','step21'):
            if arm in by_arm:
                score=items(d/(arm+'-agreement.csv'))
                assert sum(r['verdict']=='PASS' for r in score)==scores['checks'][arm]['pass_count'] and len(score)==steps+1
                if arm=='step21':
                    ids=[int(v['input_token']) for v in items(FIX/(scope+'.csv'))]
                    s['native_greedy_matches_supplied']=sum(r['finite']=='1' and int(r['native_top1'])==ids[int(r['position'])+1] for r in score[:-1])
        assert all(x==0 for x in s['process_exits'].values())
        scopes[scope]=s
        all_files.extend(p for p in (R/'results'/scope).rglob('*') if p.is_file() and p.suffix in ('.csv','.json','.log'))
    write(R/'recomputed-windows.csv',rows_window);write(R/'recomputed-pairs.csv',rows_pair)
    save(R/'raw-sha256.json',capture_digests)
    return scopes,all_files

def findings(results):
    out=['# Matched historical NNJava, current NNJava and llama.cpp decode','',
         'All three arms used the same physical Llama 3.1 8B Instruct Q4_K_M, teacher-forced token ledger, 32 distinct layers, occupied cache, ordinary Metal submissions and full FP32 vocabulary readback. For each fixture, six complete response triplets followed a frozen permutation schedule. Each measured response followed an untimed response on the same resident arm. Each fixture used one separately resident process per arm.',
         '',
         '| Occupied prompt and response | Step 10 tok/s | Step 21 tok/s | llama.cpp tok/s | Step 21 / native | Step 21 gain over Step 10 | Response time saved | Wins vs Step 10 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    titles={'short4':'4,096 original, 128 calls','legacy32':'32,768 original, 512 calls','independent32':'32,768 independent, 512 calls'}
    def cell(x,digits=2):return 'unavailable' if x is None else f'{x:.{digits}f}'
    for scope,s in results.items():
        depth,steps=CASES[scope];t=s['timing']['response'];a=t['arms'];a10=a.get('step10',{});b=a['step21'];c=a['native'];p=t['contrasts'].get('step10-minus-step21');f=a10.get('tok_s')
        out.append(f"| {titles[scope]} | {cell(f)} | {b['tok_s']:.2f} | {c['tok_s']:.2f} | {100*b['native_share']:.1f}% | {cell(100*(b['tok_s']/f-1) if f else None,1)}% | {cell(p['ms_saved_per_token']*steps if p else None,1)} ms | {str(p['faster_after'])+'/6' if p else 'unavailable'} |")
    out+=['','| Occupied prompt | Step 10 ms/token | Step 21 ms/token | Native ms/token | Original gap to native | Remaining gap | Gap closed |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for scope,s in results.items():
        t=s['timing']['response']['arms'];v=t.get('step10',{}).get('ms_token');j=t['step21']['ms_token'];n=t['native']['ms_token']
        out.append(f'| {titles[scope]} | {cell(v,3)} | {j:.3f} | {n:.3f} | {cell(v-n if v else None,3)} ms | {j-n:.3f} ms | {cell(100*(v-j)/(v-n) if v and v>n else None,1)}% |')
    out+=['','## Output agreement and exposure','']
    for scope,s in results.items():
        z=s['scores'];out.append(f"- {titles[scope]} checked {z['frozen_checked']} prior runtime hashes with {z['frozen_failed']} differences. "+' '.join(f"{name} passed {v['pass_count']}/{v['compared']} complete-vector comparisons to fresh native. Its worst KL was {v['max_kl']:.6g} nat." for name,v in z['checks'].items()))
        if 'step10_step21_identical' in s:
            out.append(f"  Historical and current full outputs matched bit for bit at {s['step10_step21_identical']}/{CASES[scope][1]+1} positions.")
        if 'native_greedy_matches_supplied' in s:
            out.append(f"  Native greedy top-1 equaled {s['native_greedy_matches_supplied']}/{CASES[scope][1]} teacher-supplied next continuation tokens.")
        for e in s['errors']:out.append(f"- {scope} preserved an operational failure for {e['arm']}. {e['error']}")
    out+=['','The historical arm loaded the Step 10 winning duel’s actual model class files, including unchanged historical Metal backend resources, against a new resident-prefix driver. Its single-token operation still copies the full result into a reusable Java float array in the caller timer. The Step 21 arm used the packaged synchronous decode call, while native used pinned llama.cpp revision b1b770d90d94cad9e9ea5b993bdbc383a522fb28. The historical 32K prompts are new measurements of that revision. The original Step 10 headline measured 4K. Six repeated blocks within each process triplet quantify this session only. All model loads and initialization, occupied prefix construction, and logit verification occurred outside the timed responses.',
          '','[Frozen protocol](protocol.md) · [Revision and class paths](origins.json) · [Per-window results](recomputed-windows.csv) · [Paired response and window differences](recomputed-pairs.csv) · [Raw logit hashes](raw-sha256.json)']
    (R/'findings.md').write_text('\n'.join(out)+'\n')
def main():
    results,files=prepare();findings(results)
    files.extend(R/n for n in ('Legacy22.java','Resident20.java','run.py','prepare.py','ready.json','common.py','protocol.md','origins.json','native-linkage.json','historical-members.csv','recomputed-windows.csv','recomputed-pairs.csv','score.cpp','review.py','findings.md','raw-sha256.json'))
    files.extend((R/'fixtures').glob('*.csv'));files.extend((R/'support').glob('*.py'));files.extend((R/'historical-source').glob('*.java'));files.extend([R/'support/native.cpp',R/'support/native-build.json'])
    files=sorted(set(files));path=R/'Step22-pinned-review.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files:z.write(f,f.relative_to(R))
        z.writestr('SHA256SUMS',''.join(f'{sha(f)}  {f.relative_to(R)}\n' for f in files))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for item in files:assert hashlib.sha256(z.read(str(item.relative_to(R)))).hexdigest()==sha(item)
    save(R/'packet.json',dict(file=str(path),bytes=path.stat().st_size,sha256=sha(path),verified_member_count=len(files),vectors=len(read(R/'raw-sha256.json'))))
    log('verified review packet',read(R/'packet.json'))
if __name__=='__main__':main()
