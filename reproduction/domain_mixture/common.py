"""Fixed 50/50 training budget and corpus locations for target-domain mixtures."""
import hashlib
import json
from pathlib import Path
import math
import os

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = os.environ.get("MIX_DOMAIN","math")
assert EXPERIMENT in ("math","de")
TARGET_DOMAIN = "math" if EXPERIMENT=="math" else "german"
NAME = "domain_mixture_8e17" if EXPERIMENT=="math" else "domain_mixture_de_8e17"
OUTPUT = ROOT/"reproduction/outputs"/NAME
WORK = Path("/cfs/homes/xcyle")/NAME
RUN_STORE = WORK/"runs_fp32_adam"
CORPUS = Path("/cfs/datasets/course-llm-pretrain")
BENCH = Path("/cfs/datasets/course-llm-eval")
TOKENIZER = Path("/cfs/tokenizers/course-qwen-tokenizer/tokenizer.json")
SOURCES = {TARGET_DOMAIN:"megamath-web-pro" if EXPERIMENT=="math" else "FineWeb2 deu_Latn",
           "general":"climbmix"}
U = 10_000_000
L = 2048
E = math.ceil(U/L)
VOCAB = 32801
PADDED_VOCAB = math.ceil(VOCAB/128)*128
EOD = 32770
C = 8*10**17
DEPTHS = (7,8,9,11)
I_GRID = (150_000_000,300_000_000,600_000_000,1_200_000_000,2_400_000_000,4_800_000_000)
POOL = 24
CAL = 262144
VAL = 524288


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def targets_at(pairs):
    return pairs//E*U+(pairs%E)*L


def architecture(d):
    width = d*64
    weights = 12*d*width**2+PADDED_VOCAB*width
    gates = sum(i%2==(d-1)%2 for i in range(d))*32*d
    context = [L if i%4==3 or i==d-1 else L//2+1 for i in range(d)]
    edges = sum(w*L-w*(w-1)//2 for w in context)
    train_flops = 6*(weights+gates)+12*width*edges//L
    decode_flops = 2*(weights+gates)+4*width*sum(context)+3*VOCAB
    return dict(depth=d,N=weights+gates,width=width,train_flops_per_position=train_flops,
                decode_flops_per_token=decode_flops)


def schedule(pairs):
    half = pairs//2
    ends = list(range(half+E,pairs,E))+[pairs]
    batches = []
    a = 0
    for stop in [half,*ends]:
        while a<stop:
            b = min(a+120,stop)
            batches.append((a,b))
            a = b
    return half,ends,batches


def grid():
    result = []
    for d in DEPTHS:
        a = architecture(d)
        cost = a["train_flops_per_position"]*2*L
        for m in (1,2):
            p = C//(m*cost)
            result.append(dict(**a,M=m,pairs=p,training_flops=m*p*cost,
                               tokens_per_source_per_seed=targets_at(p),repeat=targets_at(p)/U,
                               snapshots=len(schedule(p)[1]),id=f"d{d}_m{m}"))
    return result


def tasks():
    return [(g,s) for g in grid() for s in range(g["M"])]
