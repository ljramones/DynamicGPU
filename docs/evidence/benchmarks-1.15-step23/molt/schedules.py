"""Cached fixed-loop and hybrid schedules on unchanged upstream U-MoLT components."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'vendor'),str(ROOT/'sources'/'MoLT'/'language_tasks'/'BlaGPT')]
import torch
from bla_gpt.u_molt import UMoLT, UMoLTConfig, _append_kv


def config(sparse=False):
    return UMoLTConfig(vocab_size=256,hidden_size=32,num_heads=4,num_kv_heads=2,
                       num_encoder_layers=2,num_decoder_layers=2,intermediate_size=64,
                       sequence_length=1024,block_size=1024,mola_backend='eager',
                       loop_kv_layers=[1] if sparse else None,
                       mola_layers=[1] if sparse else None,
                       detach_loop_memory=True,num_loops=2,num_eval_loops=2)


def encode_segment(model, embeddings, positions, memory, prefix):
    """Process parallel suffix positions with frozen per-layer KV to their left."""
    encoder=model.encoder
    x=encoder.embedding_norm(embeddings)
    bank,joined=[],[]
    for i,block in enumerate(encoder.layers):
        attn=block.attn
        a=block.attention_input(x)
        q,own=attn.query(a,positions),attn.project_kv(a,positions)
        seq=attn.project_memory(memory,positions) if attn.feedback and memory is not None else own
        seq=_append_kv(prefix[i],seq)
        joined.append(seq)
        depth=[]
        if i in encoder.config.reader_ids:
            if encoder.config.depth_sources=='first':
                depth=[bank[0] if bank else own]
            else:
                depth=bank+[own] if attn.feedback else list(bank)
        x=block.finish(x,attn.output(q,seq,positions,strict=attn.feedback,depth=depth))
        bank.append(own)
    return x,encoder.boundary_norm(x),joined


def logits(model,hidden):
    return model.lm_head(model.output_norm(hidden)).float()


def prefill(model, ids, loops, hybrid=False):
    pos=torch.arange(ids.size(1),device=ids.device)
    layers=len(model.encoder.layers)
    mem=None
    caches=[]
    emb=model.embed_tokens(ids)
    for _ in range(loops):
        raw,mem,enc=encode_segment(model,emb,pos,mem,[None]*layers)
        caches.append(enc)
    dec=[None]*len(model.decoder.layers)
    hidden=model.decoder(raw,mem,pos,cache=dec,last_token_only=True)
    if hybrid:
        last_cache=list(caches[-1])
        for i in model.config.feedback_ids:
            last_cache[i]=model.encoder.layers[i].attn.project_memory(mem,pos)
        return logits(model,hidden),dict(position=ids.size(1),encoder=last_cache,decoder=dec)
    return logits(model,hidden),dict(position=ids.size(1),loop_caches=caches,decoder=dec)


def fixed_step(model,ids,state):
    pos=torch.arange(state['position'],state['position']+1,device=ids.device)
    emb=model.embed_tokens(ids)
    mem=None
    for i,cache in enumerate(state['loop_caches']):
        raw,mem,state['loop_caches'][i]=encode_segment(model,emb,pos,mem,cache)
    hidden=model.decoder(raw,mem,pos,cache=state['decoder'])
    state['position']+=1
    return logits(model,hidden),state


def anchored_oracle(model, ids, prompt, loops):
    """Parallel suffix oracle with fixed hybrid prompt and no cached continuation tokens."""
    _,prefix=prefill(model,ids[:,:prompt],2,True)
    pos=torch.arange(prompt,ids.size(1),device=ids.device)
    emb=model.embed_tokens(ids[:,prompt:])
    mem=None
    for _ in range(loops):
        raw,mem,_=encode_segment(model,emb,pos,mem,prefix['encoder'])
    hidden=model.decoder(raw,mem,pos,cache=list(prefix['decoder']))
    return logits(model,hidden)


def consume(model,ids,prefix,route):
    hybrid=route=='hybrid2'
    loops=1 if route=='fixed1' else 2
    out,state=prefill(model,ids[:,:prefix],loops,hybrid)
    steps=[out]
    step=model.recurrent_step if hybrid else lambda x,s:fixed_step(model,x,s)
    for item in ids[:,prefix:].split(1,dim=1):
        out,state=step(item,state)
        steps.append(out)
    return torch.cat(steps,dim=1)
