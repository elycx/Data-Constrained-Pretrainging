"""Frozen U20M C/I/M experiment metadata and exact row schedules."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'reproduction/plans/u20_cim_fine'
BASE=ROOT/'reproduction/outputs/u20_cim_fine'
DATA=ROOT/'reproduction/outputs/u20_n100_b64/data'
U=20_000_000;L=2048;E=math.ceil(U/L)
RUNS=list(csv.DictReader((PLAN/'trajectory_reuse.csv').open()))
GRID=list(csv.DictReader((PLAN/'feasibility.csv').open()))
MODELS=list(csv.DictReader((PLAN/'models.csv').open()))

def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def schedule(q):
    half=q//2;ends=list(range(half+E,q,E))+[q]
    batches=[];start=0
    for stop in [half]+ends:
        while start<stop:
            end=min(start+240,stop);batches.append((start,end));start=end
    return half,ends,batches

def targets_at(q):
    return q//E*U+(q%E)*L

def run_row(run_id):
    return next(r for r in RUNS if r['run_id']==run_id)

def self_check():
    # Exact coverage arithmetic, including tail; no array or GPU work on head.
    assert (E-1)*L+1280==U
    for r in RUNS:
        q=int(r['sequence_rows']);half,ends,batches=schedule(q)
        assert len(batches)==int(r['updates']) and len(ends)==int(r['snapshots'])
        assert batches[0][0]==0 and batches[-1][1]==q
        assert all(a1==b0 for (_,a1),(b0,_) in zip(batches,batches[1:]))
        assert all(0<b-a<=240 for a,b in batches)
        assert abs(targets_at(q)/U-float(r['R']))<1e-12
        assert half in [b for a,b in batches] and all(s in [b for a,b in batches] for s in ends)
    print('75 exact row schedules, complete 20M coverage and noninteger endpoints checked.')

if __name__=='__main__':self_check()
