"""One-epoch LR and WD multipliers for the 30-cycle fixed-prefix search."""
import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "reproduction/outputs/u20_c3e18_shared_m2_peak105"
OUT = BASE.with_name("u20_d13_fixed_prefix_cycle30_search")
BASELINE = dict(peak=1.05, end_peak_ratio=1., floor=.08, power=1., peak_hold=0.,
                cosine_mix=0., floor_hold=0., wd_start=.7, wd_end=1., wd_late_ratio=1., peak_alternation=0.)
BOUNDS = dict(peak=(.60,1.80), end_peak_ratio=(.55,1.45), floor=(.005,.30),
              power=(.35,3.0), peak_hold=(0.,.45), wd_start=(.10,3.5),
              cosine_mix=(0.,1.), floor_hold=(0.,.3), wd_end=(.10,4.5), wd_late_ratio=(.25,3.5), peak_alternation=(0.,.28))


def factors(params, cycle, fraction):
    progress = (cycle-1)/29
    peak = params["peak"] * (1 + (params["end_peak_ratio"]-1)*progress)
    peak *= 1 + params["peak_alternation"] * (1 if cycle%2 else -1)
    decay = min(1., max(0., (fraction-params["peak_hold"])/(1-params["peak_hold"]-params["floor_hold"])))
    decay += params["cosine_mix"] * ((1-math.cos(math.pi*decay))/2 - decay)
    lr = params["floor"] + (peak-params["floor"]) * (1-decay)**params["power"]
    wd = (params["wd_start"]*(1-fraction) + params["wd_end"]*fraction)
    wd *= 1 + (params["wd_late_ratio"]-1)*progress
    return lr, wd


def key(params, seed):
    raw = json.dumps(params,sort_keys=True).encode()
    return f"s{seed}-" + hashlib.sha256(raw).hexdigest()[:14]


def broad():
    first = [
        ("control105",{}), ("control100",dict(peak=1.0)),
        ("lower_floor",dict(floor=.02)), ("strong_wd",dict(wd_start=1.4,wd_end=2.0)),
        ("peak120",dict(peak=1.2)), ("late_regularization",dict(wd_late_ratio=2.5)),
        ("front_loaded_decay",dict(power=2.)), ("late_peak_growth",dict(end_peak_ratio=1.25)),
        ("slow_decay",dict(power=.55)), ("alternating_peaks",dict(peak_alternation=.20)),
        ("late_peak_cooling",dict(end_peak_ratio=.70)), ("weaker_wd",dict(wd_start=.35,wd_end=.5)),
        ("cosine",dict(cosine_mix=1.)), ("floor_hold",dict(floor_hold=.20)),
        ("zero_wd",dict(wd_start=0.,wd_end=0.)), ("long_low_lr",dict(power=2.0,floor=.02)), ("reinforce_late_wd",dict(wd_start=.45,wd_end=2.4)),
        ("strong_wd_at_high_lr",dict(wd_start=2.4,wd_end=.45)),
        ("high_floor",dict(floor=.18)), ("low_peak",dict(peak=.8)), ("peak145",dict(peak=1.45)),
        ("stronger_late_cycles",dict(end_peak_ratio=1.25,wd_late_ratio=2.5)),
        ("short_plateau",dict(peak_hold=.23)), ("high_peak_low_floor",dict(peak=1.35,floor=.02,power=1.6)),
        ("constant_wd",dict(wd_start=.85,wd_end=.85)), ("wd_cools_across_cycles",dict(wd_late_ratio=.45)),
        ("late_wd_low_floor",dict(wd_late_ratio=2.5,floor=.02))]
    return [(label, BASELINE | settings) for label,settings in first]


def propose(index, parents):
    rng = random.Random(123469 + index * 811)
    global_draw = not parents or index%4 == 0
    parent = rng.choice(parents[:min(8,len(parents))]) if parents else None
    params = dict(BASELINE if global_draw else parent["params"])
    keys = list(BOUNDS)
    for name in rng.sample(keys, rng.randint(3,7) if global_draw else rng.randint(1,4)):
        low, high = BOUNDS[name]
        if global_draw:
            value = rng.uniform(low, high) if low == 0 else math.exp(rng.uniform(math.log(low),math.log(high)))
        else:
            value = params[name] + rng.gauss(0., (high-low)*rng.choice([.08,.18,.28]))
        params[name] = round(min(high,max(low,value)),4)
    return ("broad_combination" if global_draw else "refine_"+parent["id"], params)
