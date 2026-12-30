"""Offline window/gradient checks. No CUDA or training data required."""
import os
from pathlib import Path
import sys
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['LS_U']='10'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from hopper import compare_attention
from grid import MICRO, micro_options
import runtime

torch.set_num_threads(1)

def masked(q,k,v,window):
    i=torch.arange(q.shape[1])
    mask=(i[None,:]<=i[:,None]) & (i[:,None]-i[None,:]<=window[0])
    y=torch.nn.functional.scaled_dot_product_attention(
        *(x.transpose(1,2).float() for x in (q,k,v)),attn_mask=mask)
    return y.transpose(1,2).bfloat16()

if __name__=='__main__':
    for d,b in MICRO.items():
        for candidate in micro_options(d):
            assert runtime.namespace(d,2,candidate)['grad_accum_steps']*candidate==240
        ns=runtime.namespace(d,2,b)
        assert ns['device_batch_size']==b and ns['grad_accum_steps']*b==240
        if d in (7,8,9,10,11,13):
            assert (b,ns['grad_accum_steps'])==((24,10) if d==13 else (30,8))
            try:
                runtime.namespace(d,2,ns['default_device_batch_size'](d))
            except ValueError as exc:
                assert 'Unexpected microbatch' in str(exc)
            else:
                raise AssertionError('Old U10 microbatch accepted')
    print('reference relative errors',compare_attention(masked,2048,'cpu'))
    try:
        compare_attention(lambda q,k,v,w:masked(q,k,v,(2048,0)),2048,'cpu')
    except RuntimeError as exc:
        assert 'FA3 window=1024' in str(exc)
    else:
        raise AssertionError('Missing local mask accepted')
    print('PASS CPU check of all microbatches, both masks, output and gradients, negative control')
