"""Show raw validation NLL vs optimizer training progress for the 30%, 40% and 50% starts of 2+3."""
import os,csv,sys,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
from matplotlib.ticker import FormatStrFormatter
from period_starts import REF,OLD,DEST,BASE,SPEC,check,engine,read,atomic_json,trials

def records():
    check()
    prefix=read(DEST/'prefix/complete.json')['snapshots']
    offset=SPEC['leading']/SPEC['rows_per_epoch']
    xs=np.arange(1,227)+offset
    init=DEST/'initial_validation.json'
    zero=read(init) if init.exists() else None
    out=[]
    if zero:
        assert zero['epoch']==0 and zero['tokens']==9998336 and zero['spec']['seed']==0
        out.append(dict(epoch=0,anchor=0,nll30=zero['nll'],nll40=zero['nll'],stage30='initial',stage40='initial',origin='reinitialized'))
    for k,c in trials.items():
        group=read(DEST/c['key']/'complete.json')
        assert c==group['config']
        snaps=prefix+group['snapshots']
        assert len(snaps)==226
        for i,s in enumerate(snaps,1):
            assert s['anchor']==i and s['role']==engine.role(c,i) and s['val']['tokens']==9998336
            if k=='30':out.append(dict(epoch=xs[i-1],anchor=i))
            row=out[i-1+int(bool(zero))]
            row['nll'+k]=s['val']['nll']
            row['stage'+k]=s['role']
            row['origin']='recorded'
    assert all(r['nll30']==r['nll40'] for r in out if r['anchor']<=68)
    for k,path in [('50',REF),('50_old',OLD)]:
        group=read(path/'complete.json')
        c=group['config']
        assert all(c[key]==v for key,v in BASE.items() if key!='reuse')
        snaps=group['snapshots']
        if c['reuse']:
            pre=read(path.parent/'prefix/complete.json')
            assert len(pre['snapshots'])==c['reuse']==113
            assert all(pre['config'][key]==BASE[key] for key in ('plan','code','N','seed','lr','wd','start'))
            snaps=pre['snapshots']+snaps
        assert len(snaps)==226
        if zero:
            out[0]['nll'+k]=zero['nll']
            out[0]['stage'+k]='initial'
        for i,s in enumerate(snaps,1):
            assert s['anchor']==i and s['role']==engine.role(BASE,i) and s['val']['tokens']==9998336
            row=out[i-1+int(bool(zero))]
            row['nll'+k]=s['val']['nll']
            row['stage'+k]=s['role']
    return out

name='validation_starts'

def export(out):
    tmp=DEST/(name+'.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','anchor','nll30','stage30','nll40','stage40','nll50','stage50','nll50_old','stage50_old','origin'])
        writer.writeheader();writer.writerows(out)
    tmp.replace(DEST/(name+'.csv'))
    atomic_json(DEST/(name+'.json'),out)

def plot(out):
    root=Path(__file__).resolve().parents[2]
    font=root/'reproduction/report/assets/NotoSansSC-Regular.ttf'
    fontManager.addfont(str(font))
    ink,gray,teal,orange,slate='#172F3D','#4E6575','#00796E','#C45722','#557393'
    plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':11,
                         'pdf.fonttype':42,'text.color':ink,'axes.labelcolor':gray,
                         'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,
                         'xtick.major.size':0,'ytick.major.size':0,'xtick.color':gray,'ytick.color':gray,
                         'figure.facecolor':'white','axes.unicode_minus':False})
    fig=plt.figure(figsize=(14.3,13.8))
    fig.text(.056,.961,'2+3 的验证曲线   /   不同起点',fontsize=20)
    fig.text(.056,.931,'D9     LR 1.40×     WD 0.60×     seed 0     每个点为单模型在 9,998,336 个验证 token 上的 NLL',color=gray,fontsize=11)
    colors={'30':teal,'40':orange,'50':'#6246B2','50_old':'#A674B0'}
    labels=['30%','40%','50% 复测','50% 首次']
    for j,(k,c) in enumerate(colors.items()):
        fig.text(.568+j*.096,.963,('┄ ' if j==3 else '━ ')+labels[j],color=c,fontsize=11)
    x=np.array([r['epoch'] for r in out])
    a=np.array([r['anchor'] for r in out])
    y={s:np.array([r['nll'+s] for r in out]) for s in colors}
    assert x[0]==0 and np.isfinite(x).all() and all(np.isfinite(l).all() for l in y.values())
    starts={k:c['prefix_epochs'] for k,c in {**trials,'50':BASE}.items()}
    def style(ax,xlim,ylim,xticks,yticks,fmt='%.1f',mark=True):
        ax.set_xlim(*xlim);ax.set_ylim(*ylim);ax.set_xticks(xticks);ax.set_yticks(yticks)
        ax.tick_params(axis='x',labelsize=10,pad=5);ax.tick_params(axis='y',labelsize=10,pad=6)
        ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        ax.grid(axis='y',lw=.7,c='#dfe7eb',zorder=0)
        if mark:
            for k,pos in starts.items():ax.axvline(pos,c=colors[k],ls=(0,(3,3)),lw=1,alpha=.65)
        ax.set_ylabel('验证 NLL',fontsize=10)
    def line(ax,k,mask,**kwargs):
        ax.plot(x[mask],y[k][mask],color=colors[k],ls='--' if k=='50_old' else '-',**kwargs)
    fig.text(.056,.894,'全程   /   0 – 226.248 epoch',fontsize=13)
    ax=fig.add_axes([.078,.758,.875,.12])
    style(ax,(-1,227),(4.18,11.34),[*range(0,211,20),226],[4.5,6,8,10])
    for k in reversed(colors):line(ax,k,a>=1,lw=1.1,alpha=.85)
    ax.plot(x[:2],y['30'][:2],lw=1.25,c=slate,ls=':')
    ax.scatter(0,y['30'][0],s=34,c='white',edgecolors=slate,lw=1.5,zorder=5)
    ax.annotate(f"初始化  {y['30'][0]:.4f}",(0,y['30'][0]),xytext=(13,-4),textcoords='offset points',color=slate,fontsize=10)
    for k,pos in starts.items():
        ax.text(pos+2,9.9,k+'% 开始',color=colors[k],fontsize=11)
        ax.text(pos+2,8.98,f"{pos:.3f} 轮",color=colors[k],fontsize=10)
    for j in [0,1]:
        left=.078+.481*j
        fig.text(left,.702,f'每个周期的第 {j+1} 个 decay 快照',fontsize=13)
        ax=fig.add_axes([left,.568,.394,.118])
        lo=4.48+.01*j
        style(ax,(65,228),(lo,lo+.029),[70,90,113,140,170,200,226],lo+np.arange(6)*.005,'%.3f',False)
        for k in colors:
            start=round(starts[k.split('_')[0]])
            mask=(a>start)&((a-start-1)%5==j)
            assert all(r['stage'+k]=='decay' for r,m in zip(out,mask) if m)
            assert np.min(y[k][mask])>=lo and np.max(y[k][mask])<=lo+.029
            line(ax,k,mask,lw=1.4,marker='o',ms=3.2)
    for k,b in [('30',.408),('40',.254),('50',.100)]:
        color=colors[k];v=y[k];idx=np.argmin(v)
        fig.text(.056,b+.113,k+'% 开始',fontsize=13,color=color)
        info=f'最低 {v[idx]:.6f}（第 {x[idx]:.3f} 轮）'
        if k=='50':
            old=y['50_old'];i=np.argmin(old)
            info='复测'+info+f"     首次最低 {old[i]:.6f}（第 {x[i]:.3f} 轮）"
        fig.text(.188,b+.113,info,fontsize=11,color=gray)
        ax=fig.add_axes([.078,b,.875,.098])
        style(ax,(54.5,227),(4.451,4.838),[55,68,80,90,100,113,130,150,170,190,210,226],[4.5,4.6,4.7,4.8])
        if k=='50':
            line(ax,'50_old',a>=54,lw=1.25)
            ax.scatter(x[i],old[i],s=60,edgecolors=colors['50_old'],facecolors='none',lw=1.1,zorder=6)
        line(ax,k,a>=54,lw=1.35)
        mask=np.array([r['stage'+k]=='decay' for r in out])
        ax.scatter(x[mask],v[mask],s=11,c=color,zorder=4)
        ax.scatter(x[idx],v[idx],s=60,edgecolors=ink,facecolors='none',lw=1.1,zorder=6)
        if k=='50':ax.set_xlabel('已训练轮数（epoch）',labelpad=5)
    for k,v in y.items():
        print(k,'minimum',v.min(),x[v.argmin()],'last 100',v[-100:].mean())
        for kind,n in [('decay',40),('stable',60)]:
            values=[r['nll'+k] for r in out[-100:] if r['stage'+k]==kind]
            assert len(values)==n
            print(kind,n,np.mean(values))
    fig.text(.056,.039,'横轴均为已训练轮数。下方三图共用纵轴范围，圆环标出最低点。50% 的虚线与实线分别为首次和复测。',fontsize=10,color=gray)
    fig.text(.056,.017,'第 0 轮用相同 seed 补测初始化。30% 与 40% 共用前 68.248 轮，50% 的两次运行各自独立训练前缀。',fontsize=10,color=gray)
    for ext in ['png','pdf']:
        tmp=DEST/(name+'.tmp.'+ext)
        fig.savefig(tmp,dpi=137)
        tmp.replace(DEST/(name+'.'+ext))
    plt.close(fig)

if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID']
    r=records()
    if sys.argv[1]=='final':assert r[0]['epoch']==0
    export(r)
    plot(r)
    print('DONE',len(r))
