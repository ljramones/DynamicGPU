"""Matched author's model forward on each complete prompt. One process per checkpoint."""
from datetime import datetime, timezone
import importlib.metadata as md
import json, math, sys, time
from pathlib import Path
from study import ROOT, FIXTURES, cases, digest, summary, write

def now():return datetime.now(timezone.utc).isoformat()
def main(key,scope,d):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    assert torch.backends.mps.is_available()
    torch.manual_seed(2301)
    torch.set_num_threads(1)
    path=ROOT/'assets'/key
    config={'trust_remote_code':key!='pythia','local_files_only':True}
    tokenizer=AutoTokenizer.from_pretrained(str(path),**config)
    torch_version=md.version('torch');transformers_version=md.version('transformers')
    start=now()
    # Match the original packet's loaded dtype on all arms, retaining custom per-layer accumulation.
    model,loading=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,use_safetensors=True,
                                                      output_loading_info=True,**config)
    problem={k:v for k,v in loading.items() if k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs') and v}
    assert not problem,problem
    model=model.eval().to('mps')
    assert next(model.parameters()).dtype==torch.bfloat16 and next(model.parameters()).device.type=='mps'
    rr=cases(scope);labels=FIXTURES[scope][1];ledger=[]
    for r in rr:
        ids=tokenizer.encode(r['prompt'],add_special_tokens=False)
        options=[]
        for label in labels:
            full=tokenizer.encode(r['prompt']+' '+label,add_special_tokens=False)
            assert full[:-1]==ids and len(full)==len(ids)+1,(r['id'],label)
            options.append(full[-1])
        assert len(set(options))==len(labels)
        ledger.append({'id':r['id'],'prompt_ids':ids,'choice_ids':options})
    with (d/'tokens.jsonl').open('w') as h:
        for row in ledger:h.write(json.dumps(row)+'\n')
    if key=='loom':
        from loom_attention import install,verify_live_cpu
        module,author=install(model,d)
    modes=(2,4,8) if key=='loop' else (None,)
    results={};loaded=now()
    for passes in modes:
        name=key if passes is None else f'loop{passes}'
        kwargs={} if passes is None else {'steps':[1.0/passes]*passes}
        if passes is not None:assert model.config.model_type=='loopformer'
        pred=[]
        with torch.inference_mode(), (d/(name+'.jsonl')).open('x') as dst:
            for idx,(r,row) in enumerate(zip(rr,ledger)):
                ts=torch.tensor([row['prompt_ids']],device='mps',dtype=torch.long)
                y=model(input_ids=ts,**kwargs).logits[0,-1].float().cpu()
                assert torch.isfinite(y).all().item()
                scores=y[row['choice_ids']].tolist()
                best=max(range(len(scores)),key=scores.__getitem__)
                top=int(y.argmax().item());record={'id':r['id'],'pair':r['pair'],'task':r['task'],'gold':r['gold'],
                    'choice':labels[best],'candidate_ids':dict(zip(labels,row['choice_ids'])),
                    'candidate_logits':dict(zip(labels,scores)),'ties':scores.count(scores[best]),
                    'top_vocab_id':top,'top_vocab_text':tokenizer.decode([top]),'top_vocab_logit':float(y[top])}
                pred.append(record);dst.write(json.dumps(record,ensure_ascii=True,allow_nan=False)+'\n')
                if (idx+1)%16==0:dst.flush();print(name,idx+1,'/',len(rr),flush=True)
        results[name]=summary(pred,scope)
    if key=='loom':
        verify_live_cpu(module,author,model,rr,ledger,pred,labels,d)
    write(d/'summary.json',dict(scope=scope,model=key,begin=start,loaded=loaded,finish=now(),torch=torch_version,
       transformers=transformers_version,tokenizers=md.version('tokenizers'),safetensors=md.version('safetensors'),
       architecture=type(model).__name__,parameters=sum(p.numel() for p in model.parameters()),output_device='mps',
       parameter_dtype=str(next(model.parameters()).dtype),fixture_sha256=FIXTURES[scope][2],
       token_sha256=digest(d/'tokens.jsonl'),scores=results))
if __name__=='__main__':main(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
