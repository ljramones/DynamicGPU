"""Eight-token greedy evaluation, isolated cache per item, full-vocabulary control."""
import json,sys,os,hashlib
from pathlib import Path
from common import ARMS,ROOT,OLD,read,write,known,cases,sha,PROSE

def main(key,d):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from datetime import datetime,timezone
    from importlib.metadata import version
    assert key in ARMS and torch.backends.mps.is_available()
    torch.set_num_threads(1)
    torch.manual_seed(2401)
    weights=OLD/'assets'/key
    config=dict(trust_remote_code=key!='pythia',local_files_only=True)
    tokenizer=AutoTokenizer.from_pretrained(weights,**config)
    model,info=AutoModelForCausalLM.from_pretrained(weights,dtype=torch.bfloat16,use_safetensors=True,output_loading_info=True,**config)
    assert not {n:v for n,v in info.items() if n in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs') and v}
    model=model.eval().to('mps')
    if key=='loom':
        sys.path.insert(0,str(OLD))
        from loom_attention import install
        install(model,d)
    rr=cases();historical=known(key)
    controls=[];checks=[];firsts=set();anchors=[]
    # Two distinct counterfactual variants per family in every cue, plus prose pairs.
    for i,r in enumerate(rr):
        k=(r['family'],r.get('cue'),r['source_id'].rsplit('-',1)[-1])
        if k not in firsts: anchors.append(i);firsts.add(k)
    anchors=set(anchors[:20]); max_tokens=8
    with (d/'predictions.jsonl').open('x') as file, torch.inference_mode():
        for i,r in enumerate(rr):
            ids=tokenizer.encode(r['prompt'],add_special_tokens=False); choices=r['choices']
            option=[]
            for label in choices:
                s=tokenizer.encode(r['prompt']+' '+label,add_special_tokens=False)
                assert s[:-1]==ids and len(s)==len(ids)+1,(r['id'],label)
                option.append(s[-1])
            ts=torch.tensor([ids],device='mps',dtype=torch.long)
            output=model(input_ids=ts,use_cache=True)
            gen=[]; ck=None
            for step in range(max_tokens):
                y=output.logits[0,-1].float().cpu()
                assert torch.isfinite(y).all().item()
                best=int(y.argmax().item())
                if not gen:
                    cx=y[option].tolist();best_ix=max(range(4),key=cx.__getitem__)
                    record={'id':r['id'],'pair':r['pair'],'source_pair':r['source_pair'],'source_id':r['source_id'],
                       'family':r['family'],'cue':r['cue'],'order':r['order'],'step23_control':r['step23_control'],'prompt_tokens':len(ids),
                       'prompt_ids_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                       'conditional_choice':choices[best_ix],'choice_ids':dict(zip(choices,option)),'choice_logits':dict(zip(choices,cx)),
                       'top_id':best,'top_vocab_text':tokenizer.decode([best]),'top_logit':float(y[best])}
                    if r['step23_control']:
                        old=historical[r['family'],r['source_id']]
                        err=max(abs(cx[j]-old['candidate_logits'][c]) for j,c in enumerate(choices))
                        controls.append({'id':r['id'],'top_same':best==old['top_vocab_id'],'choice_same':record['conditional_choice']==old['choice'],'max_candidate_delta':err,'ids_match':record['choice_ids']==old['candidate_ids']})
                if i in anchors and step==1:
                    ref=model(input_ids=torch.tensor([ids+gen],device='mps',dtype=torch.long),use_cache=False).logits[0,-1].float().cpu()
                    delta=(ref-y).abs(); assert torch.isfinite(ref).all()
                    checks.append({'id':r['id'],'after_n':step,'max_abs':delta.max().item(),'rms':delta.square().mean().sqrt().item(),'top_same':int(ref.argmax())==best})
                gen.append(best)
                if best==tokenizer.eos_token_id or step+1==max_tokens:break
                output=model(input_ids=torch.tensor([[best]],device='mps',dtype=torch.long),past_key_values=output.past_key_values,use_cache=True)
            record.update(generated_ids=gen,answer=tokenizer.decode(gen,skip_special_tokens=True,clean_up_tokenization_spaces=False),eos=gen[-1]==tokenizer.eos_token_id)
            file.write(json.dumps(record,ensure_ascii=True,allow_nan=False)+'\n')
            if (i+1)%16==0:file.flush();print('scored',i+1,'of',len(rr),flush=True)
    write(d/'controls.json',controls);write(d/'cache-reference.json',checks)
    control_ok=len(controls)==112 and all(r['top_same'] and r['choice_same'] and r['ids_match'] for r in controls)
    write(d/'summary.json',dict(key=key,items=len(rr),controls_ok=control_ok,fixture_hash=sha(ROOT/'loom-cue-order.jsonl'),prose_hash=sha(PROSE),torch=version('torch'),transformers=version('transformers'),greedy_cap=8,controls=len(controls),max_control_delta=max(r['max_candidate_delta'] for r in controls),cache_checks=len(checks),cache_max_abs=max(x['max_abs'] for x in checks),cache_top_matches=sum(x['top_same'] for x in checks),predictions_sha256=sha(d/'predictions.jsonl'),completed=datetime.now(timezone.utc).isoformat()))
    assert control_ok,'Previous first-token or restricted choices changed; see controls.json'

if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
