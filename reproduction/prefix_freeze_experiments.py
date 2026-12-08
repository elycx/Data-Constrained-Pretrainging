"""Controlled K=2 forks and frozen-prefix continuations of the historical U10M runs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

from run import OUT, ROOT

BASE = OUT / "private_block_and_cached_prefix"
FORK = OUT / "fork20_shared8"
DATA = OUT / "data"
SEEDS = (0, 1)
FREEZE_EPOCH = 8
CUT = 3


def read(path):
    return json.loads(path.read_text())


def save(path, fields):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(fields, indent=2) + "\n")
    tmp.replace(path)


def historical(which):
    root = FORK / "branch" if which == "fork" else OUT / "transfer"
    with (root / "runs.csv").open() as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["seed"]))
    result = [Path(row["path"]) for row in rows]
    assert [read(path/"args.json")["seed"] for path in result] == list(SEEDS)
    return result


def check_inputs():
    assert hashlib.sha256((FORK/"trainer.py").read_bytes()).hexdigest() == read(FORK/"plan.json")["trainer_sha256"]
    for split, entry in read(OUT/"data_manifest.json").items():
        path = DATA/f"{split}.bin"
        assert path.stat().st_size == 2*entry["tokens"]
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest() == entry["sha256"]
    for which in ("fork","independent"):
        rows = [read(path/"args.json") for path in historical(which)]
        expected = (20,.5,.5925) if which == "fork" else (16,.4868,.5114)
        for info in rows:
            assert (info["U"],info["N"],info["d"],info["device_batch_size"]) == (10.,29933568,6,10)
            assert (info["R"],info["elr"],info["wd"]) == expected
            assert info["snapshots"][-1]["step"] == info["total_steps"]


def load_recipe(which):
    import torch

    info = read(historical(which)[0]/"args.json")
    path = FORK/"trainer.py"
    source = path.read_text().split("\ndef train(seed):",1)[0]
    source = source.replace("_fa3 = _load_fa3()", "_fa3 = None")
    assert "_fa3 = _load_fa3()" not in source
    old_argv = sys.argv
    sys.argv = [str(path),"-U",str(info["U"]),"-d",str(info["d"]),"-R",str(info["R"]),
                "-elr",str(info["elr"]),"-wd",str(info["wd"]),
                "--device-batch-size",str(info["device_batch_size"]),"--data-dir",str(DATA)]
    ns = {"__name__":"historical_recipe"}
    try:
        exec(compile(source,str(path),"exec"),ns)
    finally:
        sys.argv = old_argv
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert ns["steps_per_epoch"] == info["steps_per_epoch"]
    return ns


def make_model(ns, seed):
    import torch

    torch.manual_seed(seed)
    config = ns["GPTConfig"](n_layer=6,n_head=6,n_embd=384)
    with torch.device("meta"):
        model = ns["GPT"](config)
    model.to_empty(device="cuda")
    model.init_weights()
    optimizer = model.setup_optimizer(ns["lr_mult"],ns["wd"])
    return model,optimizer


def checkpoint(path, model, optimizer, step):
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step),tmp)
    tmp.replace(path)


def restore(path, model, optimizer, step):
    import torch

    state = torch.load(path,map_location="cuda",weights_only=False)
    assert state["step"] == step
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])


class PrivateBlock:
    """Swap the active block's parameter values and packed Muon state by slot."""
    def __init__(self, block, alternate, optimizer):
        self.slots = []
        self.active = 0
        for p,q in zip(block.parameters(),alternate.parameters(),strict=True):
            group = next(g for g in optimizer.param_groups if any(k is p for k in g["params"]))
            index = next(i for i,k in enumerate(group["params"]) if k is p)
            assert group["kind"] == "muon" and p.shape == q.shape
            self.slots.append((p,group["params"][0],index,q.detach().clone(),{}))
        self.optimizer = optimizer

    def select(self, side):
        import torch

        if side == self.active:
            return
        with torch.no_grad():
            for p,owner,index,inactive,buffers in self.slots:
                prior = p.detach().clone()
                p.copy_(inactive)
                inactive.copy_(prior)
                for key,packed in self.optimizer.state[owner].items():
                    buf = packed[index]
                    prior = buf.clone()
                    buf.copy_(buffers[key]) if key in buffers else buf.zero_()
                    buffers[key] = prior
        self.active = side


def freeze_optimizer(model, optimizer):
    """Drop frozen Muon slices and Adam groups, preserving active moments."""
    import torch

    lower = [model.transformer.wte,*model.transformer.h[:CUT],
             *[emb for key,emb in model.value_embeds.items() if int(key)<CUT]]
    for module in lower:
        module.eval()
        module.requires_grad_(False)
    tied = model.lm_head.weight is model.transformer.wte.weight
    groups = []
    for group in optimizer.param_groups:
        params = group["params"]
        indices = [i for i,p in enumerate(params) if p.requires_grad]
        if not indices:
            continue
        active = [params[i] for i in indices]
        if group["kind"] == "muon" and len(active) != len(params):
            state = optimizer.state[params[0]]
            optimizer.state[active[0]] = {k:v[indices].clone() for k,v in state.items()}
        groups.append(dict(group,params=active))
    optimizer.param_groups[:] = groups
    scalars = [model.resid_lambdas,model.x0_lambdas]
    saved = [(p,p.detach()[:CUT].clone(),
              {k:v[:CUT].clone() for k,v in optimizer.state[p].items() if torch.is_tensor(v) and v.ndim})
             for p in scalars]

    def step():
        optimizer.step()
        with torch.no_grad():
            for p,original,moments in saved:
                p[:CUT].copy_(original)
                for k,value in moments.items():
                    optimizer.state[p][k][:CUT].copy_(value)
    return step, tied


def data_stream(ns, seed, start, reverse_steps=False):
    import torch

    data = ns["TokenRows"](str(DATA/"train.bin"),ns["U_eff"]+ns["SEQ_LEN"])
    batch = ns["device_batch_size"]
    per_epoch = ns["steps_per_epoch"]*ns["grad_accum_steps"]
    assert data.num_rows//batch == per_epoch
    last_epoch = -1
    for index in range(start*ns["grad_accum_steps"],10**12):
        epoch,pos = divmod(index,per_epoch)
        if epoch != last_epoch:
            rng = torch.Generator().manual_seed(seed*1000003+epoch+1)
            perm = torch.randperm(data.num_rows,generator=rng).numpy()
            if reverse_steps:
                used = per_epoch*batch
                perm = perm[:used].reshape(ns["steps_per_epoch"],-1)[::-1].copy().reshape(-1)
            last_epoch = epoch
        rows = perm[pos*batch:(pos+1)*batch]
        tokens = data.get(rows).pin_memory().cuda(non_blocking=True)
        yield rows,tokens[:,:-1].contiguous(),tokens[:,1:].contiguous()


def evaluate(ns, model, folder, label):
    import torch

    start = time.perf_counter()
    path = folder/f"{label}_val_nll.f16"
    ns["per_token_nll"](torch.compile(model,dynamic=False),ns["val_data"]).numpy().tofile(path)
    assert path.stat().st_size == 2*ns["val_data"].num_rows*ns["SEQ_LEN"]
    torch.cuda.synchronize()
    return str(path), time.perf_counter()-start


def optimize(ns, model, optimizer, seed, start, end, forward, step_fn=None, private=None, cache=None,
             reverse_steps=False, private_route=None, on_step=None):
    import torch

    stream = data_stream(ns,seed,start,reverse_steps)
    last = time.perf_counter()
    for step in range(start+1,end+1):
        if private is not None:
            private.select((step-1)%2 if private_route is None else private_route[step-1])
        lrm,wdm = ns["get_lr_wd_multipliers"](step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"]*lrm
            group["weight_decay"] = group["initial_wd"]*wdm
        total = torch.zeros((),device="cuda")
        accum = ns["grad_accum_steps"]
        for _ in range(accum):
            rows,x,y = next(stream)
            with ns["autocast_ctx"]:
                loss = forward(x,y) if cache is None else forward(x,y,*cache.get(rows))
            (loss/accum).backward()
            total += loss.detach()/accum
        (step_fn or optimizer.step)()
        model.zero_grad(set_to_none=True)
        if on_step is not None:
            on_step(step)
        if step % ns["steps_per_epoch"] == 0 or step == end:
            value = float(total)
            assert math.isfinite(value)
            print(f"step={step}/{end} seed={seed} loss={value:.7f} seconds={time.perf_counter()-last:.2f}",flush=True)
    torch.cuda.synchronize()
    return time.perf_counter()-last


def private_fork(which, folder):
    import torch

    ns = load_recipe("fork")
    split_at = 8*ns["steps_per_epoch"]
    index = 0 if which == "private_first" else 5
    private_paths = [folder/f"prefix_s{seed}.pt" for seed in SEEDS]
    prefix_time = None
    if not all(p.exists() for p in private_paths):
        model,opt = make_model(ns,0)
        alternate,_ = make_model(ns,1)
        path = PrivateBlock(model.transformer.h[index],alternate.transformer.h[index],opt)
        del alternate
        # The prefix always uses seed 0's data and alternates per optimizer update.
        prefix_time = optimize(ns,model,opt,0,0,split_at,torch.compile(model,dynamic=False),private=path)
        for seed,file in zip(SEEDS,private_paths):
            path.select(seed)
            checkpoint(file,model,opt,split_at)
        del model,opt,path
    rows = []
    for seed,initial in zip(SEEDS,private_paths):
        model,opt = make_model(ns,seed)
        restore(initial,model,opt,split_at)
        torch.manual_seed(seed)
        seconds = optimize(ns,model,opt,seed,split_at,ns["total_steps"],torch.compile(model,dynamic=False))
        val_path,eval_time = evaluate(ns,model,folder,f"seed{seed}")
        rows.append(dict(seed=seed,path=val_path,training_seconds=seconds,evaluation_seconds=eval_time))
        del model,opt
    save(folder/"complete.json",dict(rows=rows,private_block=index,prefix_seconds=prefix_time,
                                     train_tokens=(2*ns["total_steps"]-split_at)*ns["TOKENS_PER_STEP"]))
    for p in private_paths:
        p.unlink(missing_ok=True)


def split_model(ns, model):
    import torch

    def run_blocks(idx, x, x0, start, stop):
        length = idx.size(1)
        cos_sin = model.cos[:, :length], model.sin[:, :length]
        for i in range(start,stop):
            x = model.resid_lambdas[i]*x+model.x0_lambdas[i]*x0
            ve = model.value_embeds[str(i)](idx) if str(i) in model.value_embeds else None
            x = model.transformer.h[i](x,ve,cos_sin,model.window_sizes[i])
        return x

    @torch.no_grad()
    def bottom(idx):
        x0 = ns["norm"](model.transformer.wte(idx))
        return run_blocks(idx,x0,x0,0,CUT),x0

    def logits(idx, x, x0):
        x = run_blocks(idx,x,x0,CUT,6)
        value = model.lm_head(ns["norm"](x))[...,:model.config.vocab_size].float()
        return ns["softcap"](value,model.output_mult)

    def upper(idx, targets, x, x0):
        value = logits(idx,x,x0)
        return torch.nn.functional.cross_entropy(value.view(-1,value.size(-1)),targets.view(-1))

    return torch.compile(bottom,dynamic=False),logits,torch.compile(upper,dynamic=False)


class ActivationCache:
    def __init__(self, ns, bottom, folder):
        import torch

        self.torch = torch
        self.data = ns["TokenRows"](str(DATA/"train.bin"),ns["U_eff"]+ns["SEQ_LEN"])
        self.batch = ns["device_batch_size"]
        self.shape = (self.data.num_rows,ns["SEQ_LEN"],384)
        self.bottom = bottom
        self.autocast = ns["autocast_ctx"]
        self.started = time.perf_counter()
        idx,_ = self.inputs(np.arange(self.batch))
        with self.autocast:
            probe = self.bottom(idx)
        storage = {torch.bfloat16:np.uint16,torch.float32:np.float32}
        self.dtypes = tuple(x.dtype for x in probe)
        self.bytes = sum(math.prod(self.shape)*np.dtype(storage[t]).itemsize for t in self.dtypes)
        if shutil.disk_usage(folder).free < self.bytes+1024**3:
            raise RuntimeError(f"{folder} has insufficient local space for {self.bytes} cache bytes")
        self.values = [np.memmap(folder/f"activation_{i}.bin",mode="w+",dtype=storage[t],shape=self.shape)
                       for i,t in enumerate(self.dtypes)]

    def inputs(self, rows):
        tokens = self.data.get(rows).cuda()
        return tokens[:,:-1].contiguous(),tokens[:,1:].contiguous()

    def build(self):
        torch = self.torch
        for a in range(0,self.data.num_rows,self.batch):
            b = min(a+self.batch,self.data.num_rows)
            idx,_ = self.inputs(np.arange(a,b))
            with self.autocast:
                activations = self.bottom(idx)
            for i,activation in enumerate(activations):
                assert activation.dtype == self.dtypes[i]
                activation = activation.contiguous()
                if activation.dtype == torch.bfloat16:
                    activation = activation.view(torch.uint16)
                self.values[i][a:b] = activation.cpu().numpy()
        for values in self.values:
            values.flush()
        torch.cuda.synchronize()
        return time.perf_counter()-self.started

    def get(self, rows):
        return tuple(self.torch.from_numpy(v[rows]).view(dtype).pin_memory().cuda(non_blocking=True)
                     for v,dtype in zip(self.values,self.dtypes,strict=True))

    def verify(self, model, logits, upper, seed):
        torch = self.torch
        rows = np.random.default_rng(seed).choice(self.data.num_rows,self.batch,replace=False)
        idx,targets = self.inputs(rows)
        with torch.no_grad(),self.autocast:
            online = self.bottom(idx)
            cached = self.get(rows)
            assert all(torch.equal(a,b) for a,b in zip(online,cached))
            # Check all logits on a subset and the training loss on the full microbatch.
            online_logits = logits(idx[:2],*(a[:2] for a in online))
            cached_logits = logits(idx[:2],*(a[:2] for a in cached))
            online_loss, cached_loss = upper(idx,targets,*online),upper(idx,targets,*cached)
            native_loss = model(idx,targets)
            torch.testing.assert_close(online_logits,cached_logits,atol=1e-5,rtol=1e-6)
            torch.testing.assert_close(online_loss,cached_loss,atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(online_loss,native_loss,atol=.02,rtol=0.)
        return dict(max_logit_error=float((online_logits-cached_logits).abs().max()),
                    loss_error=float(abs(online_loss-cached_loss)),native_loss_error=float(abs(online_loss-native_loss)))


def flops(ns, model):
    """Match the project's effective-edge GEMM accounting, per processed target."""
    length = ns["SEQ_LEN"]
    width = model.config.n_embd
    block_forward = []
    for block,(window,_) in zip(model.transformer.h,model.window_sizes,strict=True):
        weights = sum(p.numel() for p in block.parameters())
        keys = min(window+1,length)
        pairs = keys*length-keys*(keys-1)//2
        block_forward.append(2*weights+4*width*pairs/length)
    lower = sum(block_forward[:CUT])
    upper = sum(block_forward[CUT:])+2*model.lm_head.weight.numel()
    tokens = ns["TOKENS_PER_STEP"]
    full_step = round(3*(lower+upper)*tokens)
    upper_step = round(3*upper*tokens)
    build = round(ns["U_eff"]*lower)
    prefix_steps = FREEZE_EPOCH*ns["steps_per_epoch"]
    budget = ns["total_steps"]*full_step
    steps = (budget-prefix_steps*full_step-build)//upper_step
    # Training-only matmul/attention model, excluding eval, optimizer and I/O.
    return dict(full_step=full_step, upper_step=upper_step, cache_build=build,
                prefix_steps=prefix_steps, baseline_steps=ns["total_steps"],
                full_budget_per_seed=budget, cached_upper_steps=steps,
                cached_total_steps=prefix_steps+steps,
                cached_used_per_seed=prefix_steps*full_step+build+steps*upper_step,
                uncached_used_per_seed=prefix_steps*full_step+
                    round((ns["total_steps"]-prefix_steps)*(3*upper+lower)*tokens))


def freeze_run(mode, folder):
    import torch

    ns = load_recipe("independent")
    start = FREEZE_EPOCH*ns["steps_per_epoch"]
    baseline_end = ns["total_steps"]
    reports = []
    for seed in SEEDS:
        seed_report = folder/f"seed{seed}.json"
        if seed_report.exists():
            reports.append(read(seed_report))
            continue
        model,opt = make_model(ns,seed)
        costs = flops(ns,model)
        state = BASE/"uncached"/f"epoch8_s{seed}.pt"
        replay_time = 0.
        if state.exists():
            restore(state,model,opt,start)
        else:
            assert mode == "uncached"
            replay_time = optimize(ns,model,opt,seed,0,start,torch.compile(model,dynamic=False))
            checkpoint(state,model,opt,start)
        step,tied = freeze_optimizer(model,opt)
        bottom,logits,upper = split_model(ns,model)
        row = dict(seed=seed,epoch8_checkpoint=str(state),replay_seconds=replay_time,
                   input_output_tied=tied,cost=costs)
        if mode == "uncached":
            def online(idx, targets):
                return upper(idx,targets,*bottom(idx))
            row["continuation_seconds"] = optimize(ns,model,opt,seed,start,baseline_end,online,step_fn=step)
            row["val16"],row["eval16_seconds"] = evaluate(ns,model,folder,f"seed{seed}_epoch16")
        else:
            scratch = Path(os.environ.get("SLURM_TMPDIR") or "/tmp")
            with tempfile.TemporaryDirectory(prefix=f"xcyle-frozen-s{seed}-",dir=scratch) as directory:
                cache = ActivationCache(ns,bottom,Path(directory))
                row["cache_bytes"] = cache.bytes
                row["cache_dtypes"] = [str(dtype) for dtype in cache.dtypes]
                row["build_seconds"] = cache.build()
                row["cache_parity"] = cache.verify(model,logits,upper,seed)
                print("CACHE_GATE",json.dumps(row),flush=True)
                row["continuation16_seconds"] = optimize(
                    ns,model,opt,seed,start,baseline_end,upper,step_fn=step,cache=cache)
                row["val16"],row["eval16_seconds"] = evaluate(ns,model,folder,f"seed{seed}_epoch16")
                # The stock evaluation puts the full model back in training mode.
                # Cached training reads the immutable lower outputs.
                end = costs["cached_total_steps"]
                row["extra_seconds"] = optimize(ns,model,opt,seed,baseline_end,end,upper,step_fn=step,cache=cache)
                row["val_budget"],row["eval_budget_seconds"] = evaluate(ns,model,folder,f"seed{seed}_budget")
                row["cached_epochs"] = end/ns["steps_per_epoch"]
                row["flops16_per_seed"] = (start*costs["full_step"]+costs["cache_build"]+
                                          (baseline_end-start)*costs["upper_step"])
                del cache
        save(seed_report,row)
        reports.append(row)
        del model,opt,bottom,logits,upper,step
        torch.cuda.empty_cache()
    save(folder/"complete.json",dict(rows=reports,freeze_range="input embedding, blocks 0–2, associated value embeddings and residual scalar slices"))


def nll_pair(paths):
    arrays = []
    for path,offset in paths:
        data = np.memmap(path,dtype=np.float16,mode="r")
        assert 0 <= offset < data.size and (data.size-offset) == 9_998_336
        arrays.append(data[offset:])
    sums = np.zeros(3)
    for a in range(0,arrays[0].size,262144):
        one,two = (v[a:a+262144].astype(np.float64) for v in arrays)
        assert np.isfinite(one).all() and np.isfinite(two).all()
        sums += [one.sum(),two.sum(),(np.log(2)-np.logaddexp(-one,-two)).sum()]
    one,two,mix = (sums/arrays[0].size).tolist()
    return dict(seed0_nll=one,seed1_nll=two,ensemble_nll=mix,ensemble_gain=(one+two)/2-mix)


def report():
    rows = []
    timing = {}
    for variant,which in (("fully_shared_8_plus_12_12","fork"),("independent_16_16","independent")):
        paths = []
        for folder in historical(which):
            info = read(folder/"args.json")
            paths.append((folder/"val_nll.f16",(len(info["snapshots"])-1)*info["val_tokens"]))
        rows.append(dict(method=variant,**nll_pair(paths)))
    for mode in ("private_first","private_last"):
        result = read(BASE/mode/"complete.json")
        rows.append(dict(method=mode,**nll_pair([(r["path"],0) for r in result["rows"]])))
        timing[mode] = dict(training_seconds=(result["prefix_seconds"] or 0) +
                            sum(r["training_seconds"] for r in result["rows"]), cache_bytes_per_seed=0)
    replay = sum(r["replay_seconds"] for r in read(BASE/"uncached"/"complete.json")["rows"])
    for mode,key,label in (("uncached","val16","frozen_online_16"),
                           ("cached","val16","frozen_cached_16"),
                           ("cached","val_budget","frozen_cached_equal_flops")):
        result = read(BASE/mode/"complete.json")
        rows.append(dict(method=label,**nll_pair([(r[key],0) for r in result["rows"]])))
        runs = result["rows"]
        if mode == "uncached":
            timing[label] = dict(training_seconds=replay+sum(r["continuation_seconds"] for r in runs),
                                 cache_bytes_per_seed=0,epochs_per_seed=16,
                                 training_flops=sum(r["cost"]["uncached_used_per_seed"] for r in runs))
        else:
            same_epochs = key == "val16"
            timing[label] = dict(training_seconds=replay+sum(
                r["build_seconds"]+r["continuation16_seconds"]+
                (0 if same_epochs else r["extra_seconds"]) for r in runs),
                cache_bytes_per_seed=runs[0]["cache_bytes"],
                epochs_per_seed=16 if same_epochs else runs[0]["cached_epochs"],
                training_flops=sum(r["flops16_per_seed"] if same_epochs
                                   else r["cost"]["cached_used_per_seed"] for r in runs))
    with (BASE/"comparison.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(BASE/"comparison.json",dict(K=2,mixture="equal next-token probabilities",
          validation_tokens=9_998_336,results=rows,
          timing_and_compute=timing,
          flop_accounting="effective-edge forward and backward GEMMs, including cache build; excludes optimizer, validation, and I/O",
          training={m:read(BASE/m/"complete.json") for m in ("private_first","private_last","uncached","cached")}))
    print("COMPARISON_COMPLETE",json.dumps(rows),flush=True)


def main():
    import fcntl

    modes = ("private_first","private_last","uncached","cached")
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("check","report",*modes))
    mode = parser.parse_args().mode
    if mode == "check":
        check_inputs()
        print("Historical recipes, endpoints and data checks passed")
        return
    BASE.mkdir(parents=True,exist_ok=True)
    if mode == "report":
        report()
        return
    check_inputs()
    folder = BASE/mode
    folder.mkdir(exist_ok=True)
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder/"complete.json").exists():
            return
        if mode in ("private_first","private_last"):
            private_fork(mode,folder)
        else:
            if mode == "cached":
                assert (BASE/"uncached"/"complete.json").exists()
            freeze_run(mode,folder)


if __name__ == "__main__":
    main()
