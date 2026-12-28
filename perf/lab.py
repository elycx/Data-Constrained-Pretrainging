"""Adapters for single-process tests only. Production files are read-only."""
import os, sys, hashlib, importlib.util, types, struct, json, random
from pathlib import Path
from unittest.mock import patch
from make_candidate import HERE, BASE, LAB
os.environ.update(LS_U='20', LS_SEED='0', LS_RUNS=str(LAB), CIM_WEIGHT_DEVICE='cpu', CUDA_VISIBLE_DEVICES='-1')
os.environ.pop('LS10_CACHE_HOME',None)
import numpy as np
import torch
assert not torch.cuda.is_available() and __debug__
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
sys.path.insert(0, str(BASE/'src'))
if os.name=='nt':
    lock=types.ModuleType('fcntl')
    lock.LOCK_EX, lock.LOCK_NB, lock.LOCK_UN=1,2,4
    lock.flock=lambda *a:None
    sys.modules['fcntl']=lock
import campaign as cp, inputs, fastpath

DATA=Path(os.getenv('LS10_CPU_DATA',str(BASE/'data/u40')))
RESULT=HERE/'results'
RESULT.mkdir(exist_ok=True)
T,V=4,64

def load(new,folder):
    if new:
        assert (LAB/'candidate/src/fastpath.py').read_bytes()==(HERE/'fastpath.py').read_bytes()
        from make_candidate import change
        for path in (BASE/'src').glob('*.py'):
            assert change(path.name,path.read_text(encoding='utf8'))==(LAB/'candidate/src'/path.name).read_text(encoding='utf8')
    cp.HOME=folder
    cp.OUT=folder/'results'
    folder.mkdir(exist_ok=True,parents=True)
    src=LAB/'candidate/src' if new else BASE/'src'
    for name in ['runtime','engine','state','worker']:
        path=src/(name+'.py')
        spec=importlib.util.spec_from_file_location(name,BASE/'src'/path.name)
        m=importlib.util.module_from_spec(spec)
        sys.modules[name]=m
        s=path.read_text(encoding='utf8')
        if name in ('runtime','engine'):
            s=s.replace('"cuda"', '"cpu"').replace("'cuda'", "'cpu'").replace('devices=[torch.cuda.current_device()]','devices=[]')
        if name=='worker':
            s=s.replace('devices=[0]','devices=[]')
            s=s.replace("torch.cuda.device_count()==1 and os.environ['CIM_WEIGHT_DEVICE']=='cuda'", "not torch.cuda.is_available()")
            s=s.replace("torch.cuda.get_device_name()", "'cpu'")
        exec(compile(s,str(path),'exec'),m.__dict__)
        if name=='engine':
            m.logged=lambda *a:None
    return m

def model_for(rt,length=T):
    # Torch 2.4 CPU lerp_ rejects mixed scalar-tensor weights in eager mode.
    # Pass zero-dimensional weight tensors as Python scalars on both sides.
    import builtins
    compiler=builtins.compile
    def adapter(source,fname,*a,**kw):
        if str(fname).endswith('train.py') and isinstance(source,str):
            for scalar in ['1 - beta1_t','1 - beta2_t','1 - beta2']:
                source=source.replace(', '+scalar+')',', ('+scalar+').item())')
        return compiler(source,fname,*a,**kw)
    with patch.object(torch,'compile',lambda **kwargs: lambda f:f),patch.object(rt,'compile',adapter,create=True):
        ns=rt.namespace(10,2,30)
    ns['PADDED_VOCAB']=V
    cfg=ns['GPTConfig'](sequence_len=length,vocab_size=V,n_layer=2,n_head=1,n_embd=32,mup_base_n_embd=32,window_pattern='SL')
    model=ns['GPT'](cfg)
    model.init_weights()
    return model,ns

def tiny(w,new,c):
    h,rt=w.h,w.rt
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    model,ns=model_for(rt)
    if new: fastpath.cache_masks(model)
    opt=model.setup_optimizer(c['peak_lr_scale'],c['peak_wd'])
    loader=h.recipe.FullBatchRows(0,data=DATA,u=cp.U)
    assert h.sha(np.memmap(DATA/'train.bin',dtype='uint16',mode='r')[:cp.U])==inputs.REF['nested']['sha256']['20']
    rt.L=h.L=T
    rt.U=h.E*T
    rt.targets_at=lambda r:r*T
    loader.tokens=np.asarray(loader.tokens[:rt.U+1])%V
    loader.get=lambda ids:tuple(torch.tensor(loader.tokens[i:i+rt.U].reshape(h.E,T)[ids],dtype=torch.long) for i in [0,1])
    h.SPLITS=w.HOME
    h.SIZES={'calib':T*128,'val':T*256}
    data=np.memmap(DATA/'train.bin',dtype='uint16',mode='r')
    if len(data)<cp.U+sum(h.SIZES.values())+2:
        raise ValueError('Set LS10_CPU_DATA to a directory with the 40M or 80M train.bin')
    start=cp.U
    for name,n in h.SIZES.items():
        (data[start:start+n+1]%V).tofile(w.HOME/(name+'.bin'))
        start+=n+1
    return model,opt,model,loader

def bits(obj):
    d=hashlib.sha256()
    def add(v):
        if torch.is_tensor(v):
            add((str(v.dtype),tuple(v.shape)))
            d.update(v.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
        elif isinstance(v,np.ndarray):
            add((str(v.dtype),v.shape))
            d.update(v)
        elif isinstance(v,dict):
            add(sorted(v.items(),key=lambda a:str(a[0])))
        elif isinstance(v,(list,tuple)):
            d.update(struct.pack('!Q',len(v)))
            for item in v: add(item)
        elif isinstance(v,float):
            d.update(struct.pack('!d',v))
        else:
            d.update(repr(v).encode()+b'\0')
    add(obj)
    return d.hexdigest()

if __name__=='__main__':
    from tempfile import TemporaryDirectory
    for new in (False,True):
        with TemporaryDirectory(dir=LAB) as tmp:
            w=load(new,Path(tmp))
            c,b=cp.point(10,65,30,0,0)
            bundle=tiny(w,new,c)
            arrays=w.h.prepare_arrays(bundle[-1])
            print(w.rt.train_step(*bundle,30,0,240,.005,.005))
            print(bits(w.h.evaluate(bundle,arrays)))
