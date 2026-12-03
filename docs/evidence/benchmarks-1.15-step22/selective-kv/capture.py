import argparse, shutil, struct, subprocess, sys, time
from datetime import datetime, timezone
from config import *
from fixture import make

def main(scope):
    lock_ok()
    ready=read(ROOT/'ready.json')
    assert all(sha(k)==v for k,v in ready['pins'].items())
    if sha(MODEL)!=MODEL.name.split('-',1)[1]: raise RuntimeError('Checkpoint mismatch')
    cp = arms()
    base = ROOT/'results'/scope
    base.mkdir(parents=True,exist_ok=True)
    for result in base.glob('attempt-*/receipt.json'):
        receipt=read(result)
        if receipt['freeze']==sha(ROOT/'ready.json') and all(sha(result.parent/p)==h for p,h in receipt['files'].items()):
            print('Previously verified',result); return
    d = base/f'attempt-{1+len(list(base.glob("attempt-*")))}'; d.mkdir()
    tokens=make() if scope=='retrieval32' else OLD/'fixtures'/f'{scope}.csv'
    maximum=LAST[scope]
    argv=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',':'.join([str(ROOT/'classes'),*cp]),OBS,str(MODEL),str(tokens),str(d),str(maximum)]
    save(d/'input.json',dict(argv=argv,scope=scope,token_ledger=str(tokens),tokens_sha=sha(tokens),lock=os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'],started=datetime.now(timezone.utc).isoformat()))
    with (d/'java.log').open('w') as log: subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=True)
    positions=[(-1,'prefix.f32'),(0,'logits-1.f32'),(maximum-1,f'logits-{maximum}.f32')]
    prior={} if scope=='retrieval32' else {int(v['position']):v['sha256'] for v in rows(OLD/'results'/scope/'hashes.csv') if v['fork']=='1' and v['arm']=='stock'}
    hashes=[]
    for delta,name in positions:
        p=d/name; h=sha(p); expected=prior.get(DEPTH+delta)
        assert p.stat().st_size==512*1002 and (expected==h or scope=='retrieval32'), (scope,name,expected,h)
        hashes.append(dict(position=DEPTH+delta,sha256=h,archived=expected))
    for t in [1,maximum]:
        assert sha(d/f'logits-{t}.f32')==sha(d/f'control-{t}.f32')
        for layer in range(32):
            for kind in ['q','attention']: assert (d/f'{kind}-{t}-{layer}.f16').stat().st_size==8192
    for layer in range(32):
        for kind in ['keys','values']: assert (d/f'{kind}-{layer}.f16').stat().st_size==((DEPTH+maximum+63)//64)*8*64*128*2
    extra={}
    if scope=='retrieval32':
        answer=read(ROOT/'retrieval-fixture/fixture.json')['answer_id']
        values=struct.unpack('<128256f',(d/'logits-1.f32').read_bytes())
        extra={'expected':answer,'stock_top1':max(range(len(values)),key=values.__getitem__),'stock_rank':1+sum(x>values[answer] for x in values),'stock_target_logit':values[answer]}
    files={p.name:sha(p) for p in sorted(d.iterdir()) if p.is_file()}
    save(d/'receipt.json',dict(scope=scope,freeze=sha(ROOT/'ready.json'),files=files,logits=hashes,retrieval=extra,finished=datetime.now(timezone.utc).isoformat()))
    print('Completed',scope,len(files),'hashes',extra,flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser(); arg.add_argument('scope',choices=LAST); main(arg.parse_args().scope)
