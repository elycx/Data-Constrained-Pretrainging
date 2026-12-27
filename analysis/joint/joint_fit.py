"""Reproducible M=1 two-stage fit. Input design.csv and observed.csv in joint/."""
from pathlib import Path
import sys, numpy as np, csv, zipfile, shutil
ROOT=Path(__file__).resolve().parent

import fit_hp as hp
AXES=['U_M','N','LS','LI','A']
TARGETS=['eLR','WD','eta']
MEASURES=['dev_nll','test_nll','val_nll']

def local_opt(obs):
    xyz=np.array([[float(r[v]) for v in ['elr','peak_wd','dev_nll']] for r in obs])
    raw=hp.local(xyz)
    assert raw['complete'] and len(xyz)==9
    # Minimize on the box even when the Hessian is not positive definite.
    m=np.log(xyz[:,:2]).mean(axis=0)
    x,y=(np.log(xyz[:,:2])-m).T
    basis=np.column_stack([np.ones_like(x),x,y,x*x,x*y,y*y])
    a,b,c,d,e,f=np.linalg.lstsq(basis,xyz[:,2],rcond=None)[0]
    def pred(z):
        p,q=z-m
        return a+b*p+c*q+d*p*p+e*p*q+f*q*q
    lo,hi=raw['low'],raw['high']
    candidates=[np.array([x,y]) for x in [lo[0],hi[0]] for y in [lo[1],hi[1]]]
    for j in range(2):
        if (d,f)[j]<=0:continue
        for edge in lo,hi:
            pt=edge.copy()
            pt[j]=m[j]-((b,c)[j]+e*(pt[1-j]-m[1-j]))/(2*(d,f)[j])
            candidates.append(pt.clip(lo,hi))
    if raw['positive']:candidates.append(raw['opt'].clip(lo,hi))
    optimum=min(candidates,key=pred)
    best=obs[np.argmin(xyz[:,2])]
    flags=[]
    for j,label in enumerate(TARGETS[:2]):
        if optimum[j]-lo[j]<1e-7:flags.append(label+' min edge')
        elif hi[j]-optimum[j]<1e-7:flags.append(label+' max edge')
        elif min(optimum[j]-lo[j],hi[j]-optimum[j])<raw['se'][j]:flags.append(label+' near edge')
    if not raw['positive']:flags.append('nonconvex')
    if raw['ok']:assert np.allclose(optimum,raw['opt'])
    return dict(**raw,bound=optimum,pred=pred,minimum=pred(optimum),best_row=best,status=', '.join(flags) or 'interior')

def fit(out):
    hp.OUT=out
    cfg={r['anchor']:r for r in hp.read(out/'design.csv')}
    rows=hp.read(out/'observed.csv')
    assert len(rows)==117 and set(cfg)=={f'H{i:02}' for i in range(13)}
    loc={k:local_opt([r for r in rows if r['anchor']==k]) for k in cfg}
    report=[]
    for k,f in loc.items():
        w=f['best_row']
        e,l=np.exp(f['bound'])
        report.append(dict(**cfg[k],status=f['status'],eligible=f['ok'],winner=w['run'],observed_eLR=w['elr'],observed_WD=w['peak_wd'],
                **{v:w[v] for v in MEASURES},fit_eLR=e,fit_WD=l,fit_eta=e/l,fit_dev=f['minimum'],
                se_log_eLR=f['se'][0],se_log_WD=f['se'][1],rmse=f['rmse'],loo_rmse=f['loo']))
    hp.write('local_optima.csv',report)
    x={k:hp.feature(c) for k,c in cfg.items()}
    laws=[]
    checks=[]
    params={}
    for label in ['bounded','strict','bounded_without_5M','bounded_without_30M','bounded_without_5M_30M']:
        keys=[k for k in loc if (label!='strict' or loc[k]['ok'])
             and (label not in ('bounded_without_5M','bounded_without_5M_30M') or k!='H07')
             and (label not in ('bounded_without_30M','bounded_without_5M_30M') or k!='H12')]
        for model,ncols in hp.MODELS.items():
            def solve(ids):
                if len(ids)<ncols+1:return None
                X=np.array([x[k][:ncols+1] for k in ids])
                if np.linalg.matrix_rank(X)<ncols+1:return None
                Y=np.array([loc[k]['bound'] for k in ids])
                se=np.array([loc[k]['se'] if loc[k]['positive'] else [.3,.3] for k in ids])
                W=1/np.maximum(.1,se)
                return np.column_stack([np.linalg.lstsq(X*W[:,[j]],Y[:,j]*W[:,j],rcond=None)[0] for j in range(2)])
            B=solve(keys)
            if B is None:
                print('Unidentified',label,model)
                continue
            params[label,model]=B
            for j,vec in enumerate([B[:,0],B[:,1],B[:,0]-B[:,1]]):
                laws.append(dict(sample=label,model=model,target=TARGETS[j],center=np.exp(vec[0]),
                    **{v:vec[i+1] if i<ncols else '' for i,v in enumerate(AXES)},grids=len(keys),included=' '.join(keys)))
            if label not in ('bounded','strict'):continue
            for held in keys:
                f=loc[held]
                pred=solve([k for k in keys if k!=held])
                z=x[held][:ncols+1]@pred if pred is not None else np.full(2,np.nan)
                inside=np.all((z>=f['low']) & (z<=f['high']))
                checks.append(dict(sample=label,model=model,held=held,
                    status='unidentified' if pred is None else 'inside' if inside else 'outside',
                    predicted_eLR=np.exp(z[0]),predicted_WD=np.exp(z[1]),
                    dev_gap=max(0.,f['pred'](z)-f['minimum']) if inside else ''))
    hp.write('coefficients.csv',laws)
    hp.write('grid_holdout.csv',checks)
    summary=[]
    for label in ('bounded','strict'):
        for model in hp.MODELS:
            subset=[r for r in checks if r['sample']==label and r['model']==model]
            gaps=[r['dev_gap'] for r in subset if r['status']=='inside']
            if not subset:continue
            summary.append(dict(sample=label,model=model,total=len(subset),inside=len(gaps),
                outside=sum(r['status']=='outside' for r in subset),unidentified=sum(r['status']=='unidentified' for r in subset),
                mean_inside=np.mean(gaps) if gaps else '',worst_inside=max(gaps) if gaps else '',
                **{f'within_{t}':sum(g<=t for g in gaps) for t in [.001,.002,.005]}))
    hp.write('holdout_summary.csv',summary)
    # Compare model sizes on identical in-grid holdout folds, recording every exclusion.
    common=[]
    for label in ('bounded','strict'):
        for k in cfg:
            bymodel={r['model']:r for r in checks if r['sample']==label and r['held']==k}
            if len(bymodel)!=len(hp.MODELS):continue
            shared=all(v['status']=='inside' for v in bymodel.values())
            common.append(dict(sample=label,held=k,comparable=shared,**{name:r['dev_gap'] if shared else r['status'] for name,r in bymodel.items()}))
    hp.write('common_holdouts.csv',common)
    # All extrapolation rows below are fitted without H12.
    extrap=[]
    for name in hp.MODELS:
        for source in ('bounded','bounded_without_5M','strict'):
            if source=='bounded_without_5M':
                B=params['bounded_without_5M_30M',name]
                z=x['H12'][:len(B)]@B
                f=loc['H12']
                valid=np.all((z>=f['low']) & (z<=f['high']))
                pred=dict(predicted_eLR=np.exp(z[0]),predicted_WD=np.exp(z[1]),
                          status='inside' if valid else 'outside',dev_gap=max(0.,f['pred'](z)-f['minimum']) if valid else '')
            else:
                check=next((v for v in checks if v['sample']==source and v['model']==name and v['held']=='H12'),None)
                if not check:continue
                pred={k:check[k] for k in ['predicted_eLR','predicted_WD','status','dev_gap']}
            # Nearest observed pair on log axes is only a grid-resolution check.
            # Continuous predictions are not evaluated by running new training.
            candidates=[r for r in rows if r['anchor']=='H12']
            closest=min(candidates,key=lambda row:
                  np.log(float(row['elr'])/pred['predicted_eLR'])**2+
                  np.log(float(row['peak_wd'])/pred['predicted_WD'])**2)
            extrap.append(dict(sample=source,model=name,held='H12',**pred,nearest_run=closest['run'],
                   nearest_dev_gap=float(closest['dev_nll'])-float(loc['H12']['best_row']['dev_nll'])))
    hp.write('holdout_30M.csv',extrap)
    # U-only slice at reference N and schedule, including leave-30M-out prediction.
    transfer=[]
    for k in ['H07','H00','H11','H08','H12']:
        f=loc[k]
        rec=dict(anchor=k,U_M=cfg[k]['U_M'],status=f['status'],local_eLR=np.exp(f['bound'][0]),local_WD=np.exp(f['bound'][1]))
        for lab in ('bounded','strict','bounded_without_30M'):
            if (lab,'all') not in params:continue
            z=x[k]@params[lab,'all']
            inside=np.all((z>=f['low']) & (z<=f['high']))
            rec[lab+'_eLR'],rec[lab+'_WD']=np.exp(z)
            rec[lab+'_gap']=max(0.,f['pred'](z)-f['minimum']) if inside else 'outside'
        transfer.append(rec)
    hp.write('U_transfer.csv',transfer)
    plot(out,cfg,loc,params)
    for r in laws:
        if r['model']=='all':print(r)
    for file in [Path(__file__),Path(hp.__file__)]:
        if file.resolve()!=(out/file.name).resolve():shutil.copyfile(file,out/file.name)

def plot(out,cfg,loc,params):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator,MaxNLocator
    plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'font.family':'DejaVu Sans',
                         'axes.spines.top':False,'axes.spines.right':False,'text.color':'#18364a'})
    ids=[[7,0,11,8,12],[9,0,10],[1,0,2],[3,0,4],[5,0,6]]
    centers=[10,64806912,36,90,.32]
    names=['U (M tokens)','N (M params)','Initial Stable epochs','Interval epochs','A']
    fig,axs=plt.subplots(2,5,figsize=(16.5,7.4),gridspec_kw={'width_ratios':[1.4,1,1,1,1]})
    fig.subplots_adjust(left=.06,right=.982,bottom=.19,top=.8,hspace=.35,wspace=.32)
    for j,numbers in enumerate(ids):
        keys=[f'H{i:02}' for i in numbers]
        xv=np.array([float(cfg[k][AXES[j]]) for k in keys])
        for r in range(2):
            ax=axs[r,j]
            col=['#00786c','#2356a0'][r]
            ax.set_xscale('log')
            ax.set_yscale('log')
            for lab,style,hue in [('bounded','-',col),('strict','--','#768996')]:
                if (lab,'all') not in params:continue
                ok=[v for v,k in zip(xv,keys) if lab=='bounded' or loc[k]['ok']]
                if len(ok)<2:continue
                B=params[lab,'all']
                x=np.array([min(ok),max(ok)])
                ax.plot(x,np.exp(B[0,r]+np.log(x/centers[j])*B[j+1,r]),ls=style,color=hue,lw=2,zorder=2)
            for k,v in zip(keys,xv):
                flag=not loc[k]['ok']
                ax.scatter(v,np.exp(loc[k]['bound'][r]),color='#c35717' if flag else col,
                           ec='white',marker='D' if flag else 'o',s=65,lw=1.3,zorder=5)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks(xv,labels=[f'{t/1e6:.2f}' if j==1 else f'{t:g}' for t in xv])
            ax.margins(x=.14,y=.16)
            lo,hi=ax.get_ylim()
            yt=MaxNLocator(nbins=4).tick_values(lo,hi)
            yt=[t for t in yt if lo<t<hi]
            if hi/lo>2:yt=np.geomspace(lo*1.04,hi/1.04,4)
            ax.set_yticks(yt,labels=[f'{v:.2f}' for v in yt])
            ax.tick_params(length=0,pad=6)
            ax.set_facecolor('#f2f6f9')
            ax.grid(axis='y',color='white',lw=1.5)
            for sp in ax.spines.values():sp.set_visible(False)
            if not r:ax.set_title(names[j],fontweight='bold',fontsize=12,pad=12)
            if j==0:ax.set_ylabel(['Optimal eLR','Optimal peak WD'][r],color=col,weight='bold',labelpad=8)
    fig.text(.04,.92,'M = 1    /    Optimal eLR and weight decay across five variables',fontsize=20,weight='bold')
    fig.text(.04,.865,'117 runs across 13 grids    •    One factor varies at a time    •    Log scales with independent limits    •    Dev ensemble NLL',fontsize=12)
    legend=[Line2D([],[],ls='',marker='o',color='#23566c',label='Interior fit'),
            Line2D([],[],ls='',marker='D',color='#c35717',label='Boundary or uncertain'),
            Line2D([],[],ls='-',color='#23566c',label='All grids, constrained to search bounds')]
    if ('strict','all') in params:legend.append(Line2D([],[],ls='--',color='#768996',label='Screened grids only'))
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.045),frameon=False,ncol=4,fontsize=11)
    for ext in ('png','pdf'):fig.savefig(out/('five_axes.'+ext),dpi=160)
    plt.close(fig)
if __name__=='__main__':fit(ROOT if (ROOT/'design.csv').exists() else ROOT/'joint')
