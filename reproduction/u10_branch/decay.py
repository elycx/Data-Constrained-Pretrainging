"""One independently shuffled, shifted decay epoch from a restored D10 anchor."""
from collections import Counter
import math
import random

U = 10_000_000
L = 2048
E = math.ceil(U / L)
PAD = E * L - U
FIRST, LAST = 65, 122
BATCH = 30
LR, WD = 0.9, 0.8


def layout(anchor):
    # Two independent streams. Move every interior boundary left by 1..384
    # targets, keeping both boundary rows nonempty without wrapping the corpus.
    seed = 10_000_000 + 2 * anchor
    shift = random.Random(seed).randint(1, PAD)
    edges = [0] + [j*L - shift for j in range(1, E)] + [U]
    spans = list(zip(edges[:-1], edges[1:], strict=True))
    random.Random(seed+1).shuffle(spans)
    return seed, shift, spans


def arrays(tokens, spans):
    import numpy as np
    x = np.full((len(spans), L), 50256, dtype=np.int64)
    y = np.full_like(x, -100)
    for j, (start, end) in enumerate(spans):
        n = end-start
        y[j, :n] = tokens[start:end]
        if start:
            x[j, :n] = tokens[start-1:end-1]
        else:
            x[j, 1:n] = tokens[:end-1]
    return x, y


def halve_first_moments(states):
    counts = Counter()
    for s in states:
        if 'momentum_buffer' in s:
            assert 'second_momentum_buffer' in s
            s['momentum_buffer'].mul_(0.5)
            counts['muon'] += 1
        elif 'exp_avg' in s:
            assert 'exp_avg_sq' in s and s['step'] > 0
            s['exp_avg'].mul_(0.5)
            counts['adamw'] += 1
        elif s:
            raise ValueError(f'Unknown optimizer state: {s.keys()}')
    assert counts['muon'] and counts['adamw']
    return dict(counts)


def rates(begin):
    fraction = (min(E,begin+240)-240)/(E-240)
    return LR*(1-.92*fraction), WD*(.70+.30*fraction)


def train(bundle, anchor):
    import torch
    model, opt, compiled, loader = bundle
    seed, shift, spans = layout(anchor)
    moments = halve_first_moments(opt.state.values())
    seen = 0
    for begin in range(0, E, 240):
        lr, wd = rates(begin)
        for group in opt.param_groups:
            group['lr'] = group['initial_lr']*lr
            group['weight_decay'] = group['initial_wd']*wd
        batch = spans[begin:begin+240]
        ntokens = sum(b-a for a,b in batch)
        seen += ntokens
        nll = 0.
        for i in range(0, len(batch), BATCH):
            x,y = (torch.from_numpy(t).pin_memory().cuda(non_blocking=True)
                   for t in arrays(loader.tokens, batch[i:i+BATCH]))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = compiled(x, y, reduction='none').sum()/ntokens
            loss.backward()
            nll += float(loss.detach())
        if not math.isfinite(nll):
            raise RuntimeError(f'Nonfinite training NLL at {anchor=} {begin=}')
        opt.step()
        model.zero_grad(set_to_none=True)
    assert seen == U
    return dict(anchor=anchor, split_seed=seed, shuffle_seed=seed+1, shift=shift,
                targets=seen, updates=math.ceil(E/240), moments=moments, train_nll=nll)
