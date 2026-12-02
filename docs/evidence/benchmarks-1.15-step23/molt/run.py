"""CPU-only run entry; all physical measurements use the project lock."""
import os,sys
from pathlib import Path
if sys.version_info[:2]!=(3,14):
    os.execv('/opt/homebrew/bin/python3.14',['/opt/homebrew/bin/python3.14','-B',__file__,*sys.argv[1:]])
import csv,hashlib,json,math,statistics,time,tempfile,subprocess,sys
from collections import Counter
from schedules import *
from correctness import check


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    with p.open('w') as fp:
        w=csv.DictWriter(fp,rows[0]);w.writeheader();w.writerows(rows)
def save_logits(out,name,logits):
    a=logits.squeeze(0).contiguous().numpy().astype('<f4',copy=False)
    a.tofile(out/(name+'.f32'))


def run():
    seal=json.loads((ROOT/'ready.json').read_text())
    for p,h in seal['sha256'].items():assert sha((ROOT/'frozen-v1/run.py') if Path(p)==(ROOT/'run.py') else Path(p))==h,p
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),os.stat(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'))
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    folder=ROOT/'results';folder.mkdir(exist_ok=True)
    out=folder/('attempt-'+str(1+len(list(folder.glob('attempt-*')))));out.mkdir()
    checks=check(out)
    src=ROOT/'sources'/'pg1661.txt';data=src.read_bytes()
    windows=[400000+i*8000 for i in range(8)]
    assert all(x+1024<len(data) for x in windows) and sha(src)==seal['book_sha256']
    values=torch.tensor(list(data),dtype=torch.long)
    torch.manual_seed(72031);model=UMoLT(config());assert model.get_num_params()==47504
    sampler=torch.Generator().manual_seed(22091)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    starts=[];training=[];model.train()
    initial={'num_parameters':model.get_num_params(),'configuration':model.config.to_dict(),'torch':str(torch.__version__),'python':sys.version,'device':'cpu','threads':torch.get_num_threads(),'initialization_seed':72031,'start_seed':22091}
    write(out/'environment.json',initial)
    for step in range(320):
        offset=torch.randint(16000,300000-64,(8,),generator=sampler)
        starts.extend(dict(step=step,batch=b,start=int(s)) for b,s in enumerate(offset))
        batch=values[offset[:,None]+torch.arange(65)]
        optimizer.zero_grad(set_to_none=True)
        result=model.forward_unrolled(batch[:,:-1],batch[:,1:])
        result.loss.backward();optimizer.step()
        training.append(dict(step=step,loss=float(result.loss.detach()),loop1=float(result.loop_losses[0].detach()),loop2=float(result.loop_losses[1].detach())))
    table(out/'train-starts.csv',starts);table(out/'training.csv',training)
    torch.save(model.state_dict(),out/'local-trained.pt')
    model.eval()
    timings=[];quality=[];hashes={};deltas=[];ids=[];buf={}
    unigram=Counter(data[16000:300000]);denom=284000+256;unigram_loss=0
    with torch.inference_mode():
        # Warm on unrelated text from the training partition.
        for arm in ['fixed2','hybrid2','fixed1']:
            consume(model,values[16000:16150].unsqueeze(0),128,arm)
        for j,base in enumerate(windows):
            seq=values[base:base+1024].unsqueeze(0)
            x,y=seq[:,:-1],seq[:,128:]
            ids.extend(dict(window=j,source_offset=base+t,position=t,byte=int(seq[0,t])) for t in range(1024))
            unigram_loss+=sum(-math.log((unigram[int(b)]+1)/denom) for b in y[0])
            routes=('fixed2','hybrid2') if j%2==0 else ('hybrid2','fixed2')
            for order,arms in enumerate((routes,routes[::-1],('fixed1',))):
                for slot,arm in enumerate(arms):
                    start=time.perf_counter_ns();logits=consume(model,x,128,arm);total=time.perf_counter_ns()-start
                    assert logits.shape==(1,896,256) and logits.isfinite().all()
                    timings.append(dict(window=j,pair=order,slot=slot,schedule=arm,wall_ns=total))
                    if order==0 or arm=='fixed1':
                        buf[arm]=logits
                        h=hashlib.sha256(logits.numpy().tobytes()).hexdigest();hashes[f'{j}-{arm}']=h
                        save_logits(out,f'window-{j}-{arm}',logits)
                        ce=torch.nn.functional.cross_entropy(logits.reshape(-1,256).double(),y.reshape(-1),reduction='none')
                        ok=logits.argmax(-1).eq(y)
                        quality.append(dict(window=j,schedule=arm,targets=y.numel(),ce=float(ce.mean()),ppl=math.exp(float(ce.mean())),correct=int(ok.sum())))
                    else:assert torch.equal(logits,buf[arm])
            a,b=buf['fixed2'],buf['hybrid2'];ta,tb=a.argmax(-1),b.argmax(-1)
            assert torch.equal(a[:,0],b[:,0])
            deltas.append(dict(window=j,changed_top=int((ta!=tb).sum()),fixed_wrong_hybrid_right=int(((ta!=y)&(tb==y)).sum()),fixed_right_hybrid_wrong=int(((ta==y)&(tb!=y)).sum()),max_abs=float((a-b).abs().max())))
            print('Finished window',j,flush=True)
    for name,rows in [('timings',timings),('scores',quality),('paired-quality',deltas),('eval-ids',ids)]:table(out/(name+'.csv'),rows)
    write(out/'logit-sha256.json',hashes)
    sums={}
    for arm in ('fixed2','hybrid2','fixed1'):
        a=[r for r in quality if r['schedule']==arm];lat=[r['wall_ns']/1e9 for r in timings if r['schedule']==arm]
        ce=statistics.mean(r['ce'] for r in a)
        sums[arm]=dict(ce=ce,ppl=math.exp(ce),correct=sum(r['correct'] for r in a),mean_wall_s=statistics.mean(lat),n_trajectories=len(lat))
    diffs=[next(r['wall_ns'] for r in timings if (r['window'],r['pair'],r['schedule'])==(j,k,'fixed2'))-next(r['wall_ns'] for r in timings if (r['window'],r['pair'],r['schedule'])==(j,k,'hybrid2')) for j in range(8) for k in range(2)]
    s=dict(attempt=str(out),sha_checkpoint=sha(out/'local-trained.pt'),targets=8*896,passed_checks=len(checks),results=sums,
           fixed2_hybrid2_pairs_faster=sum(d>0 for d in diffs),fixed2_hybrid2_mean_s_saved=statistics.mean(diffs)/1e9,
           fixed2_hybrid2_fraction_saved=1-sums['hybrid2']['mean_wall_s']/sums['fixed2']['mean_wall_s'],
           changed_top=sum(x['changed_top'] for x in deltas),recovered=sum(x['fixed_wrong_hybrid_right'] for x in deltas),spoiled=sum(x['fixed_right_hybrid_wrong'] for x in deltas),
           unigram_ppl=math.exp(unigram_loss/(8*896)),training_loss_first20=statistics.mean(x['loss'] for x in training[:20]),training_loss_last20=statistics.mean(x['loss'] for x in training[-20:]))
    write(out/'summary.json',s);write(ROOT/'summary.json',s);print(json.dumps(s),flush=True)
if __name__=='__main__':
    if sys.argv[1:] == ['plain']:
        from plain import main
        main()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("expected no arguments or plain")
