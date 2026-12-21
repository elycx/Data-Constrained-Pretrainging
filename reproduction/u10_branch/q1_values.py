"""Make user-facing tables with peak parameter-group learning rates and WD."""
from q1_recipe import OUT,peaks,arch,epochs,optimizer_rates
import csv
from pathlib import Path

def convert(src,dest,fn):
    with src.open() as f:rows=[fn(dict(r)) for r in csv.DictReader(f)]
    with dest.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dest.with_suffix('.tmp').replace(dest)

def values(r):
    for prefix in ('','fit_'):
        if prefix+'lr' not in r:continue
        r.pop(prefix+'lr');r.pop(prefix+'wd')
        lr=float(r.pop(prefix+('peak_lr_multiplier' if prefix else 'peak_lr')))
        wd=float(r.pop(prefix+'peak_wd'))
        r.update({prefix+k:v for k,v in optimizer_rates(lr,wd).items()})
    return r

def fold(r):
    U,C,d=[int(r[k]) for k in ('U','C','depth')]
    n,rf=arch(d);R=epochs(U,C,rf)
    l,w=peaks(U,n,R,float(r.pop('lr_pred')),float(r.pop('wd_pred')))
    r.update({'pred_'+k:v for k,v in optimizer_rates(l,w).items()})
    a,b=r.pop('lr_err'),r.pop('wd_err')
    if a and b:
        x,y=peaks(U,n,R,float(a),float(b))
        r.update(matrix_lr_err=.08*x,peak_wd_err=y)
    else:r.update(matrix_lr_err='',peak_wd_err='')
    return r

def main():
    for src,fn in [('cells',values),('observations',values),('folds',fold),('cv',lambda r:{k:v for k,v in r.items() if k not in ('lr_mae','wd_mae')})]:
        convert(OUT/(src+'.csv'),OUT/(src+'_absolute.csv'),fn)
    for name in ('scores','winners'):
        convert(OUT.parent/(name+'.csv'),OUT/(name+'_absolute.csv'),values)
if __name__=='__main__':main()
