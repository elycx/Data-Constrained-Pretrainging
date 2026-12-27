"""Fit the M1 pilot and future dev sweeps. Requires NumPy. No training."""
import argparse
import csv
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
MODELS={'UN':2, 'UN_lengths':4, 'all':5}

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def feature(r):
    return np.r_[1.,np.log([float(r[k]) for k in ['U_M','N','LS','LI','A']])-
                 np.log([10,64806912,36,90,.32])]

def local(points):
    arr=np.array(points,dtype=float)
    if len(arr)<9 or not np.all(np.isfinite(arr)) or np.any(arr<=0):
        raise ValueError('At least 9 finite positive (eLR, WD, dev NLL) records required')
    v=np.log(arr[:,:2])
    m=v.mean(0)
    x,y=(v-m).T
    z=np.column_stack([np.ones(len(x)),x,y,x*x,x*y,y*y])
    if np.linalg.matrix_rank(z)!=6 or len(np.unique(v,axis=0))!=len(v):
        raise ValueError('Missing grid coordinates or duplicate hyperparameters')
    b=np.linalg.lstsq(z,arr[:,2],rcond=None)[0]
    err=arr[:,2]-z@b
    inv=np.linalg.inv(z.T@z)
    hats=np.diag(z@inv@z.T)
    H=np.array([[2*b[3],b[4]],[b[4],2*b[5]]])
    positive=np.linalg.eigvalsh(H).min()>0
    target=np.full(2,np.nan)
    se=np.full(2,np.nan)
    inside=False
    # Delta method for the two log-coordinate minima. This measures local
    # fit uncertainty only, not training-seed variability.
    if positive:
        t=-np.linalg.solve(H,b[1:3])
        target=t+m
        J=-np.linalg.solve(H,[[0,1,0,2*t[0],t[1],0],[0,0,1,0,t[0],2*t[1]]])
        se=np.sqrt(np.maximum(0,np.diag(J@inv@J.T)*(err@err)/(len(x)-6)))
        inside=bool(np.all((target-se>=v.min(0))&(target+se<=v.max(0))))
    # Require a complete rectangular grid before accepting the bounding box.
    complete=len(np.unique(v[:,0]))*len(np.unique(v[:,1]))==len(x)
    return dict(ok=inside and complete,positive=positive,complete=complete,opt=target,se=se,H=H,
                low=v.min(0),high=v.max(0),rmse=np.sqrt(np.mean(err**2)),
                loo=np.sqrt(np.mean((err/(1-hats))**2)),best=float(arr[:,2].min()))

def fit_global(anchors,fits,ncols):
    x=np.array([feature(r)[:ncols+1] for r in anchors])
    if np.linalg.matrix_rank(x)!=x.shape[1]:
        raise ValueError('Insufficient design rank for selected rule')
    y=np.array([fits[r['anchor']]['opt'] for r in anchors])
    w=1/np.maximum(.1,np.array([fits[r['anchor']]['se'] for r in anchors]))
    return np.column_stack([np.linalg.lstsq(x*w[:,j,None],y[:,j]*w[:,j],rcond=None)[0] for j in range(2)])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,help='CSV with anchor, elr, peak_wd, dev_nll for H01-H10')
    p.add_argument('--freeze',choices=MODELS,help='Explicitly choose rule after reviewing CV')
    args=p.parse_args()
    anchors=read(OUT/'anchors.csv')
    data={r['anchor']:[] for r in anchors}
    data['H00']=[(r['elr'],r['wd'],r['dev_nll']) for r in read(OUT/'pilot_M1.csv')]
    if args.results:
        for r in read(args.results):
            if r['anchor']=='H00':
                raise ValueError('H00 is already provided by pilot_M1.csv')
            data[r['anchor']].append((r['elr'],r['peak_wd'],r['dev_nll']))
    fits={k:local(v) for k,v in data.items() if v}
    report=[]
    for label,f in fits.items():
        e,w=np.exp(f['opt']) if f['ok'] else ('','')
        report.append(dict(anchor=label,usable=f['ok'],positive=f['positive'],rectangular=f['complete'],
                           elr_star=e,wd_star=w,SE_log_elr=f['se'][0],SE_log_wd=f['se'][1],
                           dev_best=f['best'],rmse=f['rmse'],loo_rmse=f['loo']))
    write('local_fits.csv' if args.results else 'pilot_fit.csv',report)
    failed=[k for k in data if k not in fits or not fits[k]['ok']]
    if failed:
        print('Missing or unlocalized anchors:',', '.join(failed))
        if args.freeze:
            raise SystemExit('Cannot freeze before resolving the incomplete anchors')
        return
    cv=[]
    for name,ncols in MODELS.items():
        for held in anchors:
            beta=fit_global([r for r in anchors if r!=held],fits,ncols)
            pred=feature(held)[:ncols+1]@beta
            f=fits[held['anchor']]
            diff=pred-f['opt']
            inside=bool(np.all((pred>=f['low'])&(pred<=f['high'])))
            cv.append(dict(model=name,held=held['anchor'],pred_elr=np.exp(pred[0]),pred_wd=np.exp(pred[1]),
                           in_bounds=inside,estimated_dev_regret=float(.5*diff@f['H']@diff) if inside else ''))
    write('hp_group_cv.csv',cv)
    if args.freeze:
        ncols=MODELS[args.freeze]
        beta=fit_global(anchors,fits,ncols)
        write('coefficients_'+args.freeze+'.csv',[dict(axis=k,log_elr=b[0],log_wd=b[1])
              for k,b in zip(['intercept','U','N','LS','LI','A'],beta)])
        todo=[r for r in read(OUT/'main_213.csv') if r['policy']=='frozen']
        for r in todo:
            e,w=np.exp(feature(r)[:ncols+1]@beta)*[float(r['elr_factor']),float(r['wd_factor'])]
            r.update(policy=args.freeze,elr=e,peak_wd=w,lr_multiplier=e/w,muon_peak_lr=.08*e/w)
        write('frozen_121_'+args.freeze+'.csv',todo)

if __name__=='__main__':
    main()
