import csv, json
from schedules import *


@torch.inference_mode()
def check(path):
    checks=[]
    for sparse in (False,True):
        for seed in (3947,6203):
            torch.manual_seed(seed)
            model=UMoLT(config(sparse)).double().eval()
            ids=torch.randint(0,256,(2,14))
            prompt=6
            def record(label,got,want,negative=False):
                maxerr=float((got-want).abs().max())
                passed=maxerr>1e-5 if negative else maxerr<2e-7
                checks.append(dict(sparse=sparse,seed=seed,test=label,max_abs=maxerr,negative_control=negative,pass_gate=passed))
            cached,_=model.forward_recurrent(ids)
            unroll=model.forward_unrolled(ids,num_loops=ids.size(1)+1).logits
            record('empty_cache_vs_stabilized',cached,unroll)
            short=model.forward_unrolled(ids,num_loops=2).logits
            record('two_loops_are_a_distinct_schedule',cached,short,True)
            for loops in (1,2):
                fixed=consume(model,ids,prompt,'fixed'+str(loops))
                full=model.forward_unrolled(ids,num_loops=loops).logits[:,prompt-1:]
                record(f'fixed_cache_{loops}_vs_upstream_parallel',fixed,full)
            hybrid=consume(model,ids,prompt,'hybrid2')
            record('hybrid_prefill_vs_fixed',hybrid[:,:1],short[:,prompt-1:prompt])
            for m in range(ids.size(1)-prompt):
                ref=anchored_oracle(model,ids,prompt,m+2)
                record(f'anchored_suffix_token_{m}_at_bound',hybrid[:,m+1],ref[:,m])
            record('wrong_prompt_boundary_negative_control',hybrid[:,1:],unroll[:,prompt:],True)
            altered=ids.clone()
            altered[:,10:]=(altered[:,10:]+23)%256
            swapped=consume(model,altered,prompt,'hybrid2')
            record('future_id_mutation_cannot_affect_earlier_logits',hybrid[:,:10-(prompt-1)],swapped[:,:10-(prompt-1)])
            record('future_id_mutation_changes_later_output',hybrid[:,-1],swapped[:,-1],True)
            # Probe j=t directly for feedback with independently supplied previous-loop memory.
            pos=torch.arange(ids.size(1));x=model.embed_tokens(ids);mem=torch.randn_like(x)
            _,src0=model.encoder(x,pos,memory=mem)
            alteredmem=mem.clone();alteredmem[:,7:]+=torch.randn_like(alteredmem[:,7:])*10
            _,src1=model.encoder(x,pos,memory=alteredmem)
            record('previous_loop_current_and_future_memory_hidden_through_t7',src0[:,:8],src1[:,:8])
            record('previous_loop_memory_visible_to_t8',src0[:,8],src1[:,8],True)
    with (path/'correctness.csv').open('w') as stream:
        w=csv.DictWriter(stream,checks[0]);w.writeheader();w.writerows(checks)
    assert all(r['pass_gate'] for r in checks),[r for r in checks if not r['pass_gate']]
    return checks
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    print('Passed',len(check(ROOT)),'schedule checks')
