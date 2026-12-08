"""Per-task allocation deadline; TERM lets the trainer commit a restart state."""
import argparse,json,math,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'reproduction/outputs/u3040_law';PLAN=ROOT/'reproduction/plans/u3040_law'
p=argparse.ArgumentParser();p.add_argument('kind',choices=['train','select']);p.add_argument('index',type=int);a=p.parse_args()
limits=json.loads((PLAN/'allocation_limits.json').read_text())
if a.kind=='train':
 r=json.loads((PLAN/'runs.json').read_text())[a.index];U=r['U'];out=BASE/f'U{U}/runs'/r['run_id'];cap=limits['train_seconds'][a.index]
 cmd=['python','-u',str(ROOT/'reproduction/u3040/cim_train.py'),'--run-id',r['run_id'],'--soft-seconds',str(max(30,cap-100))]
else:
 import csv
 r=list(csv.DictReader((PLAN/'groups.csv').open()))[a.index];U=int(r['U']);local=a.index%(len(limits['select_seconds'])//2);cap=limits['select_seconds'][a.index];out=BASE/f'U{U}/selection'/f'C{r["C"]}_M{r["M"]}_d{r["depth"]}'
 cmd=['python','-u',str(ROOT/'reproduction/u3040/ensemble_select.py'),'--index',str(local)]
env=os.environ.copy();env['LAW_U']=str(U);env['TORCHINDUCTOR_CACHE_DIR']=f'/tmp/xcyle-u3040-d{r["depth"]}';env['TRITON_CACHE_DIR']=f'/tmp/xcyle-u3040-triton-d{r["depth"]}'
out.mkdir(parents=True,exist_ok=True);start=time.monotonic();child=subprocess.Popen(cmd,env=env)
def forward(sig,frame):child.send_signal(signal.SIGTERM)
signal.signal(signal.SIGTERM,forward)
try:rc=child.wait(timeout=max(20,cap-45))
except subprocess.TimeoutExpired:
 child.send_signal(signal.SIGTERM)
 try:rc=child.wait(timeout=40)
 except subprocess.TimeoutExpired:child.kill();child.wait();rc=124
receipt=dict(kind=a.kind,index=a.index,U=U,job=os.getenv('SLURM_JOB_ID'),array_job=os.getenv('SLURM_ARRAY_JOB_ID'),command=cmd,allocation_cap_seconds=cap,elapsed_seconds=time.monotonic()-start,returncode=rc)
(out/'allocation_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if rc:raise SystemExit(rc if rc>0 else 128-rc)
