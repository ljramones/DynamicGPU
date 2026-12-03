"""Numerically checked MPS specialization for Loom's rectangular attention value dimension."""
import sys
from study import write

def install(model,d):
    import torch
    from torch.nn import functional as F
    module=sys.modules[type(model).__module__]
    original=module.strict_causal_attention
    def padded(q,k,v,allowed):
        if q.device.type!='mps' or v.shape[-1]==q.shape[-1]:return original(q,k,v,allowed)
        if q.shape[-1]!=100 or k.shape[-1]!=100 or v.shape[-1]!=80:raise RuntimeError('Unexpected Loom dimensions')
        return original(q,k,F.pad(v,(0,20)),allowed)[...,:80]
    # No loaded model weights or logits are used to generate the independent small-tensor cases.
    checks=[]
    rng=torch.Generator().manual_seed(2302304)
    for t in (1,7,67,113):
        x=[torch.randn(1,t,4,w,generator=rng).to(torch.bfloat16) for w in (100,100,80)]
        x[0]=(x[0].float()/10).to(torch.bfloat16)
        mask=torch.ones(1,t,t,dtype=torch.bool).tril(-1)
        reference=original(*x,mask).float()
        score=x[0].double().transpose(1,2)@x[1].double().transpose(1,2).transpose(-2,-1)
        score=score.masked_fill(~mask[:,None],-float('inf'));w=score.softmax(-1).nan_to_num()
        oracle=(w@x[2].double().transpose(1,2)).transpose(1,2).float()
        got=padded(*(a.to('mps') for a in x),mask.to('mps')).cpu().float()
        assert got.shape==reference.shape==oracle.shape and (got[:,0]==0).all()
        diff=(got-reference).abs().max().item();fp64=(got-oracle).abs().max().item()
        checks.append({'tokens':t,'qk_width':100,'v_width':80,'cpu_author_max_abs':diff,'fp64_oracle_max_abs':fp64})
        assert diff<=.025 and fp64<=.025,(t,diff,fp64)
    write(d/'rectangular-fixtures.json',checks)
    module.strict_causal_attention=padded
    return module,original

def verify_live_cpu(module,original,model,rr,ledger,pred,labels,d):
    import torch
    module.strict_causal_attention=original
    model=model.to('cpu').eval()
    torch.set_num_threads(6)
    cases=[];result={}
    for task in ('direct','two_hop'):
        selected=[i for i,r in enumerate(rr) if r['task']==task]
        count=len(selected)
        for i in (selected[0],selected[1],selected[count//2],selected[count//2+1]):cases.append(i)
    with torch.inference_mode():
        for i in cases:
            row=ledger[i];actual=pred[i]
            logits=model(input_ids=torch.tensor([row['prompt_ids']],dtype=torch.long)).logits[0,-1].float()
            assert torch.isfinite(logits).all().item()
            scores=logits[row['choice_ids']].tolist()
            max_index=max(range(len(scores)),key=scores.__getitem__)
            maxerr=max(abs(actual['candidate_logits'][k]-v) for k,v in zip(labels,scores))
            order=sorted(scores,reverse=True);margin=order[0]-order[1]
            same=actual['choice']==labels[max_index]
            result[row['id']]={'cpu_author_logits':dict(zip(labels,scores)),'cpu_choice':labels[max_index],
                'mps_choice':actual['choice'],'cpu_margin':margin,'max_delta':maxerr,'same_choice':same,
                'qualified':maxerr<=.5 and (same or margin<=2*maxerr)}
    write(d/'unmodified-cpu-anchors.json',result)
    assert all(r['qualified'] for r in result.values()),result
