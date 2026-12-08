"""Exact 50/50 target-token mixture on the existing Muon/AdamW GPT."""
import argparse
import fcntl
import math
from pathlib import Path
import signal
import time
from types import SimpleNamespace

import numpy as np
import torch

from common import (CAL, CORPUS, DEPTHS, E, EOD, L, OUTPUT, PADDED_VOCAB, POOL, ROOT, RUN_STORE, TARGET_DOMAIN, U, VAL,
                    VOCAB, WORK, architecture, digest, read, save, schedule, targets_at, tasks)


def upstream(depth,repeats):
    path = ROOT/"upstream/train.py"
    code = path.read_text().split("torch.backends.cuda.matmul.allow_tf32 = True",1)[0]
    a = code.index("parser = argparse.ArgumentParser")
    b = code.index("# =============================================================================\n# Hyperparameters",a)
    code = code[:a]+code[b:]
    code = code.replace("VOCAB_SIZE = 50257",f"VOCAB_SIZE = {VOCAB}")
    code = code.replace("PADDED_VOCAB = 50304",f"PADDED_VOCAB = {PADDED_VOCAB}")
    code = code.replace("_fa3 = _load_fa3()", "_fa3 = None")
    code = code.replace("@torch.compile(dynamic=False, fullgraph=True)\ndef softcap", "def softcap")
    old = 'state["exp_avg"] = torch.zeros_like(p)\n                state["exp_avg_sq"] = torch.zeros_like(p)'
    assert code.count(old)==1
    code = code.replace(old, 'dtype = torch.float32 if p.dtype == torch.bfloat16 else p.dtype\n'
                             '                state["exp_avg"] = torch.zeros_like(p, dtype=dtype)\n'
                             '                state["exp_avg_sq"] = torch.zeros_like(p, dtype=dtype)')
    ns = dict(args=SimpleNamespace(U=20,d=depth,R=repeats,elr=None,wd=None,device_batch_size=40),
              __name__="mixture_upstream")
    exec(compile(code,str(path),"exec"),ns)
    assert (ns["VOCAB_SIZE"],ns["PADDED_VOCAB"])==(VOCAB,PADDED_VOCAB)
    original_adam = ns["adamw_step_fused"]

    @torch.compile(dynamic=False,fullgraph=True)
    def bf16_adam(p,grad,m,v,step,lr,b1,b2,eps,wd):
        g = grad.float()
        m.mul_(b1).add_(g*(1-b1))
        v.mul_(b2).add_(g.square()*(1-b2))
        p.copy_(p.float()*(1-lr*wd)-lr/(1-b1**step)*m/((v/(1-b2**step)).sqrt()+eps))

    def adam(p,*args):
        return bf16_adam(p,*args) if p.dtype==torch.bfloat16 else original_adam(p,*args)

    ns["adamw_step_fused"] = adam
    return ns


class MixedRows:
    def __init__(self,group,seed,manifest):
        self.seed = seed
        self.offset = seed*group["tokens_per_source_per_seed"]
        self.limit = self.offset+group["tokens_per_source_per_seed"]
        self.target = np.memmap(manifest["files"][f"{TARGET_DOMAIN}_train"]["path"],dtype="<u2",mode="r")
        items = manifest["general_shards"]
        self.general = [np.memmap(CORPUS/x["path"],dtype="<u2",mode="r") for x in items]
        self.edges = np.cumsum([0,*[len(a) for a in self.general]])
        self.epoch = None
        assert self.limit<=self.edges[-1] and len(self.target)==U

    def read_general(self,start,stop):
        assert self.offset<=start<=stop<=self.limit
        i = np.searchsorted(self.edges,start,side="right")-1
        pieces = []
        while start<stop:
            part_end = min(stop,self.edges[i+1])
            pieces.append(self.general[i][start-self.edges[i]:part_end-self.edges[i]])
            start = part_end
            i += 1
        return pieces[0] if len(pieces)==1 else np.concatenate(pieces)

    def get(self,start,stop):
        x = np.full((2*(stop-start),L),EOD,dtype=np.int64)
        y = np.full_like(x,-100)
        begin = self.offset+targets_at(start)
        stream_start = max(self.offset,begin-1)
        general = self.read_general(stream_start,self.offset+targets_at(stop))
        for j,p in enumerate(range(start,stop)):
            epoch,i = divmod(p,E)
            if epoch!=self.epoch:
                rng = torch.Generator().manual_seed(1+epoch+self.seed*1000003)
                self.perm = torch.randperm(E-1,generator=rng).numpy()
                self.epoch = epoch
            row = int(self.perm[i]) if i<E-1 else E-1
            length = targets_at(p+1)-targets_at(p)
            start_target = row*L
            start_general = self.offset+targets_at(p)-stream_start
            for out,data,a in ((2*j,self.target,start_target),(2*j+1,general,start_general)):
                y[out,:length] = data[a:a+length]
                x[out,0] = data[a-1] if a else EOD
                x[out,1:length] = data[a:a+length-1]
        return torch.from_numpy(x).pin_memory().cuda(non_blocking=True),torch.from_numpy(y).pin_memory().cuda(non_blocking=True)


def build_model(group,seed):
    d = group["depth"]
    ns = upstream(d,group["repeat"])
    torch.manual_seed(seed)
    with torch.device("meta"):
        model = ns["GPT"](ns["GPTConfig"](n_layer=d,n_head=d,n_embd=d*64))
    model.to_empty(device="cuda")
    model.init_weights()
    assert model.num_params()==group["N"]
    n,r = group["N"],group["repeat"]
    # One full target pass paired with the same number of fresh general tokens.
    elr = 3.953e4*(2*U)**-1.0141*n**.2735*r**.1199
    wd = 107.5*(2*U)**-.8702*n**.3978*r**.6600
    return model,model.setup_optimizer(elr/wd,wd),elr,wd


@torch.no_grad()
def heldout(model,path,count):
    tokens = np.memmap(path,dtype="<u2",mode="r")
    assert len(tokens)==count+1
    result = np.empty(count,dtype=np.float16)
    for start in range(0,count,16*L):
        stop = min(start+16*L,count)
        rows = np.arange(start,stop,L)[:,None]+np.arange(L+1)
        seq = torch.from_numpy(tokens[rows].astype(np.int64)).cuda()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss = model(seq[:,:-1].contiguous(),seq[:,1:].contiguous(),reduction="none")
        result[start:stop] = -loss.float().flatten().cpu().numpy()
    assert np.isfinite(result).all()
    return result


@torch.no_grad()
def benchmark(model,meta,limit=None):
    options = meta["options"] if limit is None else meta["options"][:limit]
    total = sum(o["n"] for o in options)
    result = np.empty(total,dtype=np.float16)
    groups = {}
    for o in options:
        length = max(32,1<<(len(o["ids"])-2).bit_length())
        assert length<=L
        groups.setdefault(length,[]).append(o)
    for length,items in groups.items():
        for start in range(0,len(items),16):
            batch = items[start:start+16]
            x = np.full((len(batch),length),EOD,dtype=np.int64)
            y = np.full_like(x,-100)
            for j,o in enumerate(batch):
                ids,n = o["ids"],o["n"]
                end = len(ids)-1
                x[j,:end] = ids[:-1]
                y[j,end-n:end] = ids[-n:]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                losses = model(torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda(),reduction="none")
            loss = -losses.reshape(x.shape).float().cpu().numpy()
            for j,o in enumerate(batch):
                end,n,a = len(o["ids"])-1,o["n"],o["offset"]
                result[a:a+n] = loss[j,end-n:end]
    assert np.isfinite(result).all()
    return result


def evaluate(model,compiled,manifest,bench,folder,step):
    model.eval()
    record = {}
    for domain in ("general",TARGET_DOMAIN):
        for split,count in (("calib",CAL),("val",VAL)):
            name = f"{domain}_{split}"
            path = folder/f"{step}_{name}.f16"
            heldout(compiled,manifest["files"][name]["path"],count).tofile(path)
            record[name] = str(path)
    path = folder/f"{step}_benchmark.f16"
    benchmark(model,bench).tofile(path)
    record["benchmark"] = str(path)
    model.train()
    return record


def train(group,seed,manifest,bench):
    folder = RUN_STORE/group["id"]/f"seed{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(group,seed,manifest,bench,folder)


def run(group,seed,manifest,bench,folder):
    complete = folder/"complete.json"
    if complete.exists():
        return
    model,optimizer,elr,wd = build_model(group,seed)
    identity = dict(group=group,seed=seed,elr=elr,wd=wd,data_hash=digest(WORK/"data.json"),
                    benchmarks_hash=digest(WORK/"benchmark_inputs.json"),source={
                        str(p.relative_to(ROOT)):digest(p) for p in (
                            Path(__file__),Path(__file__).with_name("common.py"),ROOT/"upstream/train.py")})
    half,ends,batches = schedule(group["pairs"])
    chosen = {ends[i] for i in np.linspace(0,len(ends)-1,POOL//group["M"],dtype=int)}
    assert len(chosen)==POOL//group["M"] and ends[-1] in chosen
    warmup = min(200,max(1,len(batches)//10))
    loader = MixedRows(group,seed,manifest)
    completed,snapshots = 0,[]
    state_path = folder/"restart.pt"
    if state_path.exists():
        state = torch.load(state_path,map_location="cpu",weights_only=False)
        assert state["identity"]==identity
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for live,stored in zip(optimizer.param_groups,state["optimizer"]["param_groups"],strict=True):
            for param,key in zip(live["params"],stored["params"],strict=True):
                if param.dtype==torch.bfloat16 and key in state["optimizer"]["state"]:
                    for name in ("exp_avg","exp_avg_sq"):
                        buffer = state["optimizer"]["state"][key][name]
                        assert buffer.dtype==torch.float32
                        optimizer.state[param][name] = buffer.to(param.device)
        completed,snapshots = state["completed"],state["snapshots"]
        del state
    compiled = torch.compile(model,dynamic=True)
    start = last_save = time.monotonic()
    stop = False

    def stop_signal(*_):
        nonlocal stop
        stop = True

    def checkpoint():
        assert all(bool(torch.isfinite(t).all()) for t in model.parameters())
        temp = state_path.with_suffix(".tmp")
        torch.save(dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        completed=completed,snapshots=snapshots),temp)
        temp.replace(state_path)

    signal.signal(signal.SIGTERM,stop_signal)
    print("TRAIN_START",identity,"first_update",completed,flush=True)
    for i,(a,b) in enumerate(batches[completed:],completed):
        if i<warmup:
            lr_factor = wd_factor = (i+1)/warmup
        elif b<=half:
            lr_factor = wd_factor = 1.
        else:
            cycle = next(j for j,end in enumerate(ends) if b<=end)
            prev = ends[cycle-1] if cycle else half
            phase = (b-prev)/(ends[cycle]-prev)
            lr_factor,wd_factor = 1-.92*phase,.7+.3*phase
        for g in optimizer.param_groups:
            g["lr"] = g["initial_lr"]*lr_factor
            g["weight_decay"] = g["initial_wd"]*wd_factor
        target_count = (targets_at(b)-targets_at(a))*2
        total = torch.zeros((),device="cuda")
        for begin in range(a,b,20):
            x,y = loader.get(begin,min(begin+20,b))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss = compiled(x,y,reduction="none").sum()/target_count
            loss.backward()
            total += loss.detach()
        value = float(total)
        if not math.isfinite(value):
            raise RuntimeError(f"Nonfinite training loss at update {i+1}, {TARGET_DOMAIN} token {targets_at(b)}")
        optimizer.step()
        model.zero_grad(set_to_none=True)
        completed = i+1
        if completed%100==0 or b in chosen:
            print(f"PROGRESS {completed}/{len(batches)} {TARGET_DOMAIN}_tokens={targets_at(b)} loss={value:.6f}",flush=True)
        if b in chosen:
            snap = evaluate(model,compiled,manifest,bench,folder,completed)
            snapshots.append(dict(**snap,step=completed,pair=b,seed=seed,repeat=targets_at(b)/U))
            print("SNAPSHOT",completed,"domain_repeat",targets_at(b)/U,flush=True)
        now = time.monotonic()
        if b in chosen or stop or now-last_save>180 or now-start>9_900:
            checkpoint()
            last_save = now
        if stop or now-start>9_900:
            print("RESUME_REQUIRED",completed,flush=True)
            raise SystemExit(75)
    assert len(snapshots)==POOL//group["M"]
    save(complete,dict(identity=identity,snapshots=snapshots,updates=completed,
         general_tokens=targets_at(b),elapsed_seconds=time.monotonic()-start,
         **{f"{TARGET_DOMAIN}_tokens":targets_at(b)}))
    state_path.unlink(missing_ok=True)
    print("TRAIN_COMPLETE",group["id"],seed,flush=True)


def gate(manifest,bench):
    results = []
    for depth in DEPTHS:
        group = next(g for g,s in tasks() if g["depth"]==depth and s==0)
        model,opt,_,_ = build_model(group,0)
        rows = MixedRows(group,0,manifest)
        x,y = rows.get(E-2,E+1)
        expected = targets_at(E+1)-targets_at(E-2)
        assert (y[::2]!=-100).sum().item()==(y[1::2]!=-100).sum().item()==expected
        assert rows.read_general(rows.offset+targets_at(E-2),rows.offset+targets_at(E-2)+8).tolist()==y[1,:8].tolist()
        def exercise():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss = model(x[:2],y[:2])
            loss.backward()
            opt.step()
            model.zero_grad(set_to_none=True)
            assert math.isfinite(float(loss.detach()))
            return float(loss.detach())
        loss = exercise()
        for p in [model.transformer.wte.weight,*[ve.weight for ve in model.value_embeds.values()]]:
            entry = opt.state[p]
            assert p.dtype==torch.bfloat16 and entry["exp_avg_sq"].dtype==torch.float32
            assert bool(torch.isfinite(p).all()) and bool(torch.isfinite(entry["exp_avg_sq"]).all())
        assert benchmark(model,bench,limit=8).size==sum(o["n"] for o in bench["options"][:8])
        results.append(dict(depth=depth,loss=loss,balanced_targets=expected))
        print("GPU_GATE_PASSED",depth,loss,flush=True)
        del model,opt
        torch.cuda.empty_cache()
    save(OUTPUT/"gpu_gate_fp32_adam.json",dict(passed=True,device=torch.cuda.get_device_name(),results=results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("gate","train"))
    parser.add_argument("--index",type=int,choices=range(len(tasks())))
    args = parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    manifest,bench = read(WORK/"data.json"),read(WORK/"benchmark_inputs.json")
    for item in manifest["files"].values():
        assert Path(item["path"]).stat().st_size==item["tokens"]*2 and digest(Path(item["path"]))==item["sha256"]
    if args.mode=="gate":
        gate(manifest,bench)
    else:
        assert read(OUTPUT/"gpu_gate_fp32_adam.json")["passed"]
        group,seed = tasks()[args.index]
        train(group,seed,manifest,bench)


if __name__=="__main__":
    main()
