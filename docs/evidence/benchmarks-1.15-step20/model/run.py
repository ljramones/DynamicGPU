"""Measure continuous teacher-forced responses from independently populated resident engines."""
import argparse,csv,hashlib,json,math,os,subprocess,sys,tempfile
from collections import Counter
from contextlib import ExitStack
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean
R=Path(__file__).resolve().parent;OUT=R/'results';F=R/'fixtures';K=Path('/private/tmp/step20-kernels/package')
S19=Path('/private/tmp/step19-model/results')
sys.path.insert(0,str(R/'support'))
from step13_reference import Engine,MODEL
from score import VOCAB,logits,metrics
NAMES={'A':'stock','B':'exact','C':'native'}; SCOPES=('legacy32','independent32','seam24')
def read(p):return json.loads(Path(p).read_text())
def dump(p,item):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(item,indent=2,allow_nan=False)+'\n');t.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def write(p,items):
    if not items:return
    t=p.with_suffix('.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for v in items for k in v)),lineterminator='\n');w.writeheader();w.writerows(items)
    t.replace(p)
def now():return datetime.now(timezone.utc).isoformat()
def note(*s):print(now(),*s,flush=True)
def schedule(scope,fork):
    groups=['ACB','BCA','CAB','BAC'] if fork==1 else ['CBA','ABC','BCA','ACB']
    if scope=='independent32':groups=[g.translate(str.maketrans('AB','BA')) for g in groups]
    return [[NAMES[c] for c in g] for g in groups]
def verify_origins(folder,cp):
    mapping={'LlamaModel':0,'MetalGraph':0,'GpuCommandEncoder':1,'MetalDriver':2,'QuantizedGemm':3,'Rope':3,'AttentionF16':3,'BlockQuant':4,'Vector3f':5}
    data={v['class'].split('.')[-1]:Path(v['jar']).resolve() for v in rows(folder/'origins.csv')}
    assert data=={k:Path(cp[i]).resolve() for k,i in mapping.items()},data
def send(e,word,steps):
    vals=list(map(int,e.send(word)));assert len(vals)==steps+1 and all(n>0 for n in vals)
    assert sum(vals[1:])<=vals[0]
    if word=='bench':assert .98<=sum(vals[1:])/vals[0]<=1
    return vals
def verify_pins():
    seal=read(R/'ready.json')
    for f,d in seal['pins'].items():
        if sha(f)!=d:raise ValueError('Frozen input changed: '+f)
    for name,arm in read(K/'arms.json').items():
        for f in arm:assert sha(f)==read(K/'artifacts.json')[f]
    return seal
def captures(scope,d,depth,steps,ids,fork,prior):
    old={}
    if scope!='seam24':
        for rr in rows(S19/scope/'hashes.csv'):
            if rr['fork']=='1' and rr['arm'] in ('exact','native'):old[rr['arm'],int(rr['position'])]=rr['sha256']
    old_set={(v['arm'],int(v['position'])):v['sha256'] for v in rows(prior/'hashes.csv')} if prior else {}
    hash_rows=[];score_rows=[]
    for pos in range(depth-1,depth+steps):
        mapping={a:logits(d/a/f'logits-{pos}.f32') for a in NAMES.values()}
        base=mapping['stock'][1]
        for a,(v,h) in mapping.items():
            key='native' if a=='native' else 'exact'
            historical=old.get((key,pos),''); previous=old_set.get((a,pos),'')
            hash_rows.append(dict(fork=fork,arm=a,position=pos,visible_keys=pos+1,sha256=h,stock_sha256=base,step19_sha256=historical,
                historical_match=not historical or h==historical,previous_sha256=previous,replicates=not previous or h==previous))
        reference=mapping['native'][0];cache={};nxt=ids[pos+1] if pos+1<len(ids) else None
        for a in ('stock','exact'):
            vals,dg=mapping[a]
            if dg not in cache:
                metric=metrics(reference,vals)
                if nxt is not None and metric.get('ref_finite')==VOCAB and metric.get('candidate_finite')==VOCAB:
                    def nll(vec,peak):
                        top=vec[peak]
                        return top-vec[nxt]+math.log(math.fsum(math.exp(x-top) for x in vec))
                    metric.update(next_id=nxt,delta_next_nll=nll(vals,metric['candidate_top1'])-nll(reference,metric['ref_top1']))
                cache[dg]=metric
            score_rows.append(dict(fork=fork,arm=a,position=pos,visible_keys=pos+1,**cache[dg]))
    write(d/'hashes.csv',hash_rows);write(d/'agreement.csv',score_rows)
def fresh(scope,fork,prior):
    meta=read(F/'fixtures.json')[scope];depth=meta['depth'];steps=meta['steps'];path=F/(scope+'.csv')
    ids=[int(x['input_token']) for x in rows(path)];cp=read(K/'arms.json')
    group=OUT/scope/f'set-{fork}';group.mkdir(parents=True,exist_ok=True)
    pin=dict(scope=scope,fork=fork,steps=steps,depth=depth,inputs=sha(R/'ready.json'),tokens=sha(path),schedule=schedule(scope,fork))
    required=['trajectories.csv','tokens.csv','prefix.csv','hashes.csv','agreement.csv']
    for p in sorted(group.glob('attempt-*/complete.json')):
        obj=read(p)
        if obj['inputs']==pin and all(sha(p.parent/name)==obj['csv'][name] for name in required):return p.parent
    d=group/f'attempt-{1+len(list(group.glob("attempt-*")))}';d.mkdir();dump(d/'inputs.json',pin);ts=[];tr=[];pref=[]
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd),lock.stat())
    thermal=Path('/private/tmp/nnjava-step14-4k/session/build/thermal')
    clock=[]
    def state(label):
        clock.append(dict(utc=now(),stage=label,thermal=subprocess.run([thermal],capture_output=True,text=True).stdout.strip()))
        write(d/'conditions.csv',clock)
    try:
        with ExitStack() as stack:
            engines={}
            order=['stock','native','exact'];order=order if fork==1 else order[::-1]
            if scope=='independent32':order=order[::-1]
            for arm in order:
                dd=d/arm;dd.mkdir()
                if arm=='native':cmd=[R/'build/native','context',MODEL,path,dd,depth,steps]
                else:cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',':'.join([str(R/'classes'),*cp[arm]]),'Resident20',MODEL,path,dd,depth,steps]
                dump(dd/'command.json',list(map(str,cmd)))
                note(scope,fork,'opening',arm)
                e=Engine(stack,cmd,dd/'engine.log',fd);engines[arm]=e
                if arm!='native':verify_origins(dd,cp[arm])
                else:assert 'offloaded 33/33 layers to GPU' in (dd/'engine.log').read_text()
                prefix_line=next(line for line in (dd/'engine.log').read_text().splitlines() if 'prefix-ns ' in line)
                pref.append(dict(fork=fork,arm=arm,preparation_ns=int(prefix_line.rsplit(' ',1)[-1])));write(d/'prefix.csv',pref)
                send(e,'capture',steps)
            state('start-timed-blocks')
            for block,order in enumerate(pin['schedule'],1):
                for slot,arm in enumerate(order,1):
                    send(engines[arm],'warm',steps);start=now();total,*ns=send(engines[arm],'bench',steps)
                    tr.append(dict(fork=fork,block=block,slot=slot,arm=arm,start=start,end=now(),total_ns=total,steps=steps))
                    ts.extend(dict(fork=fork,block=block,slot=slot,arm=arm,call=i+1,visible_keys=depth+i+1,id=ids[depth+i],wall_ns=n) for i,n in enumerate(ns))
                    write(d/'trajectories.csv',tr);write(d/'tokens.csv',ts)
                state('after-block-'+str(block));note(scope,fork,'block',block,'complete')
        exits={a:e.proc.returncode for a,e in engines.items()};assert all(v==0 for v in exits.values()),exits
        note(scope,fork,'checking full logits')
        captures(scope,d,depth,steps,ids,fork,prior)
        dump(d/'complete.json',dict(inputs=pin,exits=exits,completed=now(),csv={n:sha(d/n) for n in required}))
        return d
    except Exception as e:dump(d/'failure.json',dict(time=now(),type=type(e).__name__,detail=str(e)));raise
def main(scope):
    verify_pins()
    s1=fresh(scope,1,None);s2=fresh(scope,2,s1)
    from summarize import analyze
    analyze(scope,[s1,s2],OUT/scope)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scope',choices=SCOPES);main(p.parse_args().scope)
