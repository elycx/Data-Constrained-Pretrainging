"""Freeze paper-form L(N,R) using only canonical k=M=1 seed0 observations."""
import csv,json,os
import numpy as np
from fit_paper_snapshot_law import ROOT,write_csv,metrics
from compare_single_baselines import fit,evaluate
from fit_law_alternatives import groups
OUT=ROOT/'reproduction/outputs/separate_ensemble_law'
def read_data():
 points=list(csv.DictReader((OUT/'validation_points.csv').open()));bases=list(csv.DictReader((OUT/'single_seed0_recipes.csv').open()));cfgs=list(csv.DictReader((OUT/'configurations.csv').open()))
 for rows in [points,bases,cfgs]:
  for r in rows:
   for k in ['C','M','N','B','k','n_pool']:
    if k in r:r[k]=int(r[k])
   for k in ['R','single_val','single_cal','pool1_val','pool1_cal','selection_val_gain','selection_cal_gain','validation_nll','calibration_nll','selection_gain','averaging_gain']:
    if k in r:r[k]=float(r[k])
 return points,bases,cfgs
def fit_selection(cfgs,mode):
 # Best-of-M selection can be signed on validation due to calibration noise/thinning.
 a=np.array([1-1/r['M'] for r in cfgs]);y=np.array([r['selection_val_gain'] for r in cfgs]);H=float(a@y/max(a@a,1e-20)) if mode=='constant' else 0.
 return {'mode':mode,'H':H,'target_RMSE':float(np.sqrt(np.mean((H*a-y)**2)))}
def main():
 points,bases,cfgs=read_data();byrecipe={(r['N'],r['B']):r for r in bases};x=np.array([[r['N']/3e7,r['R']/16,r.get('M',1),1] for r in bases]);y=np.array([r['single_val'] for r in bases]);C=np.array([float(r['B']) for r in bases]);p,d=fit(x,y,C,'paper','huber',24);full={'base':d,'base_train':metrics(y,evaluate(x,p,'paper')),'selection':{mode:fit_selection(cfgs,mode) for mode in ['zero','constant']}};folds={}
 for split in ['C','N','B','config5']:
  gg=groups(points,split);folds[split]={}
  for held in sorted(set(gg)):
   train=[r for r,t in zip(points,gg!=held) if t];recipes=set((r['N'],r['B']) for r in train);bb=[byrecipe[key] for key in sorted(recipes)];xx=np.array([[r['N']/3e7,r['R']/16,1,1] for r in bb]);yy=np.array([r['single_val'] for r in bb]);cc=np.array([float(r['B']) for r in bb]);pp,dd=fit(xx,yy,cc,'paper','huber',6);ctkeys=set((r['C'],r['M'],r['N']) for r in train);ct=[r for r in cfgs if (r['C'],r['M'],r['N']) in ctkeys];folds[split][str(int(held))]={'base':dd,'n_base_recipes':len(bb),'selection':{m:fit_selection(ct,m) for m in ['zero','constant']}}
  print('FOLD_CACHE',split,len(folds[split]),flush=True)
 # Standalone baseline validation by recipe budget and size.
 baseline_cv={}
 for split in ['B','N']:
  pred=np.empty_like(y);gg=np.array([r[split] for r in bases])
  for held in sorted(set(gg)):
   te=gg==held;pp,_=fit(x[~te],y[~te],C[~te],'paper','huber',6);pred[te]=evaluate(x[te],pp,'paper')
  baseline_cv[split]=metrics(y,pred)
 out={'slurm_job':os.getenv('SLURM_JOB_ID'),'full':full,'folds':folds,'canonical_base_points':len(bases),'standalone_base_cv':baseline_cv,'normalization':{'n':'N/30M','r':'R/16','q':'(R-1)/15'},'notes':['Paper functional form fixed; only strict single-trajectory/single-snapshot seed0 targets fit baseline.','Every fold refits baseline solely on training-fold recipes; ensemble targets never modify its parameters.','Selection term is separate from averaging and vanishes at M=1; validation selection advantage can be negative.','C folds can share a training recipe; B folds exclude all identical per-trajectory budgets.']};(OUT/'base_fits.json').write_text(json.dumps(out,indent=2));print('BASE_READY',json.dumps({'parameters':d['parameters'],'train':full['base_train'],'CV':baseline_cv,'selection':full['selection']}),flush=True)
if __name__=='__main__':main()
