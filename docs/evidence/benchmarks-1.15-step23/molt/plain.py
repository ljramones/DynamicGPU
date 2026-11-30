"""Independently trained conventional Transformer matched by unique parameter count."""
import csv,hashlib,json,math,os,statistics,tempfile,time
from pathlib import Path
from schedules import *
from bla_gpt.u_molt import MoLTBlock, MoLA, RMSNorm


class Plain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        cfg=config()
        cfg.intermediate_size=69
        self.embed_tokens=torch.nn.Embedding(256,32)
        self.layers=torch.nn.ModuleList([MoLTBlock(cfg,MoLA(cfg,feedback=False)) for _ in range(4)])
        self.output_norm=RMSNorm(32,cfg.norm_eps)
        self.lm_head=torch.nn.Linear(32,256,bias=False)
        for mod in self.modules():
            if isinstance(mod,(torch.nn.Linear,torch.nn.Embedding)):torch.nn.init.normal_(mod.weight,mean=0.,std=cfg.initializer_range)
        self.lm_head.weight=self.embed_tokens.weight

    def forward(self,ids,pos,cache=None,last_only=False):
        x=self.embed_tokens(ids)
        for i,block in enumerate(self.layers):
            a=block.attention_input(x)
            q=block.attn.query(a,pos);kv=block.attn.project_kv(a,pos)
            if cache is not None:kv=cache[i]=_append(cache[i],kv)
            out=block.attn.output(q,kv,pos)
            x=block.finish(x,out)
        if last_only:x=x[:,-1:]
        return self.lm_head(self.output_norm(x)).float()

    def consume(self,ids,prefix):
        caches=[None]*len(self.layers)
        pieces=[self(ids[:,:prefix],torch.arange(prefix),caches,last_only=True)]
        for p in range(prefix,ids.size(1)):
            pieces.append(self(ids[:,p:p+1],torch.arange(p,p+1),caches))
        return torch.cat(pieces,dim=1)

def _append(prev,cur):
    return cur if prev is None else tuple(torch.cat((a,b),dim=1) for a,b in zip(prev,cur))

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,o):p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def dump(p,records):
    with p.open('w') as f:
        w=csv.DictWriter(f,records[0]);w.writeheader();w.writerows(records)

def main():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),os.stat(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'))
    seal=read(ROOT/'plain-ready.json')
    for p,h in seal['sha256'].items():assert sha(p)==h,p
    old=read(ROOT/'summary.json');prev=Path(old['attempt'])
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    root=ROOT/'plain-results';root.mkdir(exist_ok=True);d=root/f'attempt-{1+len(list(root.glob("attempt-*")))}';d.mkdir()
    train=rows(prev/'train-starts.csv')
    assert len(train)==320*8
    book=(ROOT/'sources/pg1661.txt').read_bytes();values=torch.tensor(list(book),dtype=torch.long)
    ids=rows(prev/'eval-ids.csv')
    assert all(values[int(r['source_offset'])].item()==int(r['byte']) for r in ids)
    torch.manual_seed(72031);model=Plain();count=sum(p.numel() for p in model.parameters())
    assert count==47328,count
    write(d/'inputs.json',dict(n_parameters=count,model='conventional decoder-only causal Transformer',
          train_start_sha256=sha(prev/'train-starts.csv'),eval_id_sha256=sha(prev/'eval-ids.csv'),
          code_seal=sha(ROOT/'plain-ready.json'),layers=4,heads=4,kv_heads=2,width=32,ffn=69,
          seed=72031,weight_dtype='float32',dtype='float32',device='cpu',torch_version=str(torch.__version__)))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    losses=[]
    def check_cache(tag):
        x=values[410000:410018].unsqueeze(0)
        with torch.inference_mode():
            y=model(x,torch.arange(x.size(1)))
            yc=model.consume(x,7)
            change=x.clone();change[:,12:]=(change[:,12:]+17)%256
            ym=model(change,torch.arange(change.size(1)))
            err=float((y[:,6:]-yc).abs().max());leak=float((ym[:,:12]-y[:,:12]).abs().max())
            after=float((ym[:,12:]-y[:,12:]).abs().max())
        assert err<2e-5 and leak<2e-6 and after>1e-5,(tag,err,leak,after)
        return dict(case=tag,cached_vs_parallel_max_abs=err,future_perturbation_max_abs=leak,positive_control_changed=after)
    tests=[check_cache('seeded')]
    model.train()
    for step in range(320):
        rr=train[step*8:(step+1)*8]
        assert all(int(r['step'])==step and int(r['batch'])==b for b,r in enumerate(rr))
        start=torch.tensor([int(r['start']) for r in rr],dtype=torch.long)
        seq=values[start[:,None]+torch.arange(65)]
        opt.zero_grad(set_to_none=True)
        x=model(seq[:,:-1],torch.arange(64))
        loss=torch.nn.functional.cross_entropy(x.reshape(-1,256),seq[:,1:].reshape(-1))
        loss.backward();opt.step()
        losses.append(dict(step=step,loss=float(loss.detach())))
    torch.save(model.state_dict(),d/'plain-trained.pt');dump(d/'training.csv',losses)
    model.eval();tests.append(check_cache('trained'));dump(d/'causal-checks.csv',tests)
    timings=[];scores=[];hlogits={}
    with torch.inference_mode():
        model.consume(values[16000:16150].unsqueeze(0),128)
        for j in range(8):
            base=400000+8000*j
            x=values[base:base+1023].unsqueeze(0);y=values[base+128:base+1024]
            seen=None
            for rep in range(2):
                st=time.perf_counter_ns();ans=model.consume(x,128);elapsed=time.perf_counter_ns()-st
                timings.append(dict(window=j,repeat=rep,wall_ns=elapsed))
                assert ans.shape==(1,896,256) and ans.isfinite().all()
                if seen is not None:
                    assert torch.equal(seen,ans);continue
                seen=ans
                arr=ans.numpy().astype('<f4',copy=False)
                p=d/f'window-{j}-plain.f32';arr.tofile(p);hlogits[p.name]=sha(p)
                ce=float(torch.nn.functional.cross_entropy(ans.reshape(896,256).double(),y))
                scores.append(dict(window=j,ce=ce,ppl=math.exp(ce),targets=y.numel(),correct=int((ans.argmax(-1)==y).sum())))
            print('Plain window',j,flush=True)
    dump(d/'timings.csv',timings);dump(d/'scores.csv',scores);write(d/'logit-sha256.json',hlogits)
    ce=statistics.mean(r['ce'] for r in scores)
    res=dict(attempt=str(d),parameters=count,sha_checkpoint=sha(d/'plain-trained.pt'),ce=ce,ppl=math.exp(ce),targets=sum(r['targets'] for r in scores),correct=sum(r['correct'] for r in scores),n_trajectories=len(timings),mean_wall_s=statistics.mean(r['wall_ns'] for r in timings)*1e-9,training_loss_first20=statistics.mean(r['loss'] for r in losses[:20]),training_loss_last20=statistics.mean(r['loss'] for r in losses[-20:]))
    write(d/'summary.json',res);write(ROOT/'plain-summary.json',res);print(json.dumps(res),flush=True)
if __name__=='__main__':main()
