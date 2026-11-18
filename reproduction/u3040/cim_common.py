"""Frozen per-U exact schedules for the U30/40M follow-up."""
import csv,hashlib,json,math,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];PLAN=ROOT/'reproduction/plans/u3040_law'
U=int(os.environ['LAW_U']);assert U in [30_000_000,40_000_000]
BASE=ROOT/f'reproduction/outputs/u3040_law/U{U}';DATA=BASE/'data';L=2048;E=math.ceil(U/L)
RUNS=list(csv.DictReader((BASE/'trajectory_reuse.csv').open()));GRID=list(csv.DictReader((BASE/'groups.csv').open()));MODELS=list(csv.DictReader((PLAN/'models.csv').open()))
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)
def digest(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def schedule(q):
 half=q//2;ends=list(range(half+E,q,E))+[q];batches=[];start=0
 for stop in [half]+ends:
  while start<stop:end=min(start+240,stop);batches.append((start,end));start=end
 return half,ends,batches
def targets_at(q):return q//E*U+(q%E)*L
def run_row(run_id):return next(r for r in RUNS if r['run_id']==run_id)
def self_check():
 assert (E-1)*L+(U-(E-1)*L)==U
 for r in RUNS:
  q=int(r['sequence_rows']);half,ends,batches=schedule(q)
  assert len(batches)==int(r['updates']) and len(ends)==int(r['snapshots'])
  assert all(b-a<=240 for a,b in batches) and batches[-1][1]==q
  assert abs(targets_at(q)/U-float(r['R']))<1e-12
  assert all(a1==b0 for (_,a1),(b0,_) in zip(batches,batches[1:]))
 print('EXACT_SCHEDULES_PASSED',U,len(RUNS))
if __name__=='__main__':self_check()
