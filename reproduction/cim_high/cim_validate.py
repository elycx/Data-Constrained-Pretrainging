"""Full-model cached decoding and uneven-microbatch gradient audit (GPU Slurm)."""
import json
import argparse
import torch
from cim_common import BASE,DATA,RUNS,atomic_json
from cim_train import upstream,Rows

def main(fp32=False,d=7):
    ns=upstream(d,2.)
    with torch.device('meta'):model=ns['GPT'](ns['GPTConfig'](n_layer=d,n_head=d,n_embd=64*d))
    model.to_empty(device='cuda');model.init_weights()
    folder=BASE/'runs'/next(r['run_id'] for r in RUNS if int(r['depth'])==d and int(r['seed'])==0)
    complete=json.loads((folder/'complete.json').read_text())
    last=complete['snapshots'][-1]['index'];model.load_state_dict(torch.load(folder/f'snapshot_{last:03d}.pt',weights_only=True))
    if fp32:
        model.float()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    model.eval();loader=Rows(0);x,y=loader.get([0]);prefix=1984
    def layer_data(hidden,ids,layer,offset):
        block=model.transformer.h[layer];att=block.attn
        normed=ns['norm'](hidden);n=ids.size(1)
        q=att.c_q(normed).view(1,n,d,64);k=att.c_k(normed).view(1,n,d,64);v=att.c_v(normed).view(1,n,d,64)
        if str(layer) in model.value_embeds:
            ve=model.value_embeds[str(layer)](ids).view(1,n,d,64)
            v=v+(2*torch.sigmoid(att.ve_gate(normed[...,:32]))).unsqueeze(-1)*ve
        cos,sin=model.cos[:,offset:offset+n],model.sin[:,offset:offset+n]
        q,k=ns['apply_rotary_emb'](q,cos,sin),ns['apply_rotary_emb'](k,cos,sin)
        return ns['norm'](q),ns['norm'](k),v
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=not fp32):
        reference=model(x,y,reduction='none').reshape(-1)[prefix:]
        ids=x[:,:prefix];hidden=ns['norm'](model.transformer.wte(ids));x0=hidden;caches=[]
        for i,block in enumerate(model.transformer.h):
            hidden=model.resid_lambdas[i]*hidden+model.x0_lambdas[i]*x0
            q,k,v=layer_data(hidden,ids,i,0)
            out=ns['flash_attn_func'](q,k,v,model.window_sizes[i])
            hidden=hidden+block.attn.c_proj(out.contiguous().view(1,prefix,-1))
            hidden=hidden+block.mlp(ns['norm'](hidden));caches.append((k,v))
        losses=[]
        for pos in range(prefix,2048):
            ids=x[:,pos:pos+1];hidden=ns['norm'](model.transformer.wte(ids));x0=hidden
            for i,block in enumerate(model.transformer.h):
                hidden=model.resid_lambdas[i]*hidden+model.x0_lambdas[i]*x0
                q,k,v=layer_data(hidden,ids,i,pos)
                oldk,oldv=caches[i];k=torch.cat([oldk,k],dim=1);v=torch.cat([oldv,v],dim=1)
                keep=min(2048,model.window_sizes[i][0]+1)
                k=k[:,-keep:];v=v[:,-keep:];caches[i]=(k,v)
                out=torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)
                hidden=hidden+block.attn.c_proj(out.contiguous().view(1,1,-1))
                hidden=hidden+block.mlp(ns['norm'](hidden))
            logits=model.lm_head(ns['norm'](hidden))[...,:50257].float()
            logits=ns['softcap'](logits,model.output_mult)
            losses.append(torch.nn.functional.cross_entropy(logits.reshape(1,-1),y[:,pos]))
        losses=torch.stack(losses);max_error=float((losses-reference).abs().max());mean_error=float((losses-reference).abs().mean())
        assert max_error<(1e-4 if fp32 else .05) and mean_error<(1e-5 if fp32 else .01),(max_error,mean_error)
    # Float32 audit isolates normalization from BF16 kernel-shape roundoff.
    model.float();model.zero_grad(set_to_none=True)
    xx=x[:,:32].expand(2,-1).contiguous();yy=y[:,:32].expand(2,-1).clone();yy[1,16:]=-100
    valid=int((yy!=-100).sum());assert valid==48
    params=dict(model.named_parameters());names=['transformer.h.0.attn.c_q.weight','transformer.h.0.mlp.c_fc.weight','lm_head.weight']
    loss=model(xx,yy,reduction='none').sum()/valid;loss.backward()
    gradients={n:params[n].grad.clone() for n in names};model.zero_grad(set_to_none=True)
    for i in range(2):(model(xx[i:i+1],yy[i:i+1],reduction='none').sum()/valid).backward()
    errors={n:float((params[n].grad-gradients[n]).norm()/gradients[n].norm().clamp_min(1e-12)) for n in names}
    assert max(errors.values())<1e-4,errors
    name=f'full_model_audit_d{d}_fp32.json' if fp32 else f'full_model_audit_d{d}.json'
    atomic_json(BASE/name,dict(passed=True,depth=d,cache_dtype='float32' if fp32 else 'bfloat16',KV_cached_positions=[1984,2047],KV_max_NLL_abs_error=max_error,
                KV_mean_NLL_abs_error=mean_error,uneven_microbatch_valid_targets=valid,gradient_relative_errors=errors,
                note='FP32 cached/full-forward parity and uneven-microbatch gradient normalization; original muP base width retained'))
    print('FULL_MODEL_AUDIT_PASSED',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--fp32-cache',action='store_true');parser.add_argument('--all-new',action='store_true');args=parser.parse_args()
    for d in ([7,9,11] if args.all_new else [7]):main(args.fp32_cache,d)
    if args.all_new:atomic_json(BASE/'new_architecture_audit.json',dict(passed=True,results=[json.loads((BASE/f'full_model_audit_d{d}_fp32.json').read_text()) for d in [7,9,11]]))
