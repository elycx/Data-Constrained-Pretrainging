"""Recheck every full trajectory, assemble direct contrasts and plot the calibration choices."""
import csv,datetime,math,os,sys
from pathlib import Path
import numpy as np
from period_dispatch import DEST,ROOT,STATUS,M2,read,atomic_json,rows,ledger,params,END,table
from period15 import role,DEADLINE,old
from audit import interval
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
from matplotlib.ticker import FormatStrFormatter
from collections import defaultdict

def write_csv(path,data):
    if not data:return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    tmp.replace(path)

def components(records):
    data=[]
    reuse={}
    for r in records:
        folder=DEST/r['key']
        res=read(folder/'result.json')
        c=res['config']
        group=read(folder/'complete.json')
        assert group['config']==c
        snaps=[]
        for i in range(c['reuse']//45):
            if i not in reuse:
                reuse[i]=old.predictions('stable',i)[1]
            snaps.extend(reuse[i])
        snaps.extend(group['snapshots'])
        assert [s['anchor'] for s in snaps]==list(range(1,c['epochs']+1))
        assert all(s['role']==role(c,s['anchor']) for s in group['snapshots'])
        w=np.asarray(res['weights'])
        losses=np.array([s['val']['nll'] for s in snaps])
        roles=np.array([role(c,s['anchor']) for s in snaps])
        item=dict(key=r['key'],weighted_member_nll=w@losses,validation_nll=r['validation_nll'],
                  gain=w@losses-r['validation_nll'],effective_count=1/(w@w))
        assert item['gain']>=-1e-9
        for stage in ('prefix','decay','stable'):
            ix=roles==stage
            x=w[ix].sum()
            assert abs(x-res['mass'][stage])<1e-8
            assert sum(w[ix]>1e-10)==res['active'][stage]
            item[stage+'_count']=int(ix.sum())
            item[stage+'_mass']=x
            item[stage+'_weighted_member_nll']=w[ix]@losses[ix]/x if x>1e-10 else ''
        data.append(item)
    write_csv(DEST/'components.csv',data)

def compare(records,tag):
    prev=DEST.parent/'u10_branch/tune30'
    ref={'M2':np.array(read(prev/'m2_joint/rows.json')),
         'branch':np.array(read(prev/'d9_lr105_wd070_s0/best_rows.json'))}
    assert abs(ref['M2'].mean()-M2)<1e-10
    summary=[]
    store={}
    for r in records:
        folder=DEST/r['key']
        result=read(folder/'result.json')
        c=result['config']
        seq=np.array(read(folder/'rows.json'))
        assert seq.shape==(4882,) and abs(seq.mean()-r['validation_nll'])<1e-9
        assert result['ids']==[f'{role(c,i)}-{i}' for i in range(1,c['epochs']+1)]
        assert sum(result['mass'].values())>1-1e-8 and min(result['weights'])>=0
        assert c['flops']<=1e18 and c['flops']>9.99e17
        assert result['finished']<=DEADLINE
        assert result['gap']<=1e-7
        if r['seed']==0 and len(summary)>=4:continue
        out=dict(key=r['key'],validation_nll=r['validation_nll'])
        for name,baseline in ref.items():
            diff=seq-baseline
            out[name+'_delta']=float(diff.mean())
            out[name+'_lo'],out[name+'_hi']=interval(diff,32)
        summary.append(out)
    write_csv(DEST/'paired_text.csv',summary)
    simple=[]
    same=defaultdict(list)
    for r in records:
        same[params(r)[:6]].append(r)
        if r['seed']:continue
        for q in records:
            if q['seed'] or params(r)>=params(q):continue
            a=params(r);b=params(q)
            changed=[i for i in range(6) if a[i]!=b[i]]
            if a[0]!=b[0] and abs(a[3]/r['epochs']-b[3]/q['epochs'])<.005:
                changed=[i for i in changed if i!=3]
            if len(changed)!=1:continue
            simple.append(dict(factor=['depth','lr','wd','start','n','m'][changed[0]],before=r['key'],after=q['key'],
                calibration_delta=q['calibration_nll']-r['calibration_nll'],validation_delta=q['validation_nll']-r['validation_nll']))
    write_csv(DEST/'contrasts.csv',simple)
    repeats=[]
    for k,items in same.items():
        if len(items)<2:continue
        a=[r['validation_nll'] for r in sorted(items,key=lambda r:r['seed'])]
        repeats.append(dict(key=items[0]['key'],seeds=','.join(str(r['seed']) for r in sorted(items,key=lambda r:r['seed'])),
                            n=len(a),mean_val=np.mean(a),std_val=np.std(a,ddof=1),values=','.join(f'{x:.8f}' for x in a)))
    write_csv(DEST/'repeats.csv',repeats)
    return float(ref['branch'].mean()),repeats

def plot(records,branch):
    font=ROOT/'reproduction/report/assets/NotoSansSC-Regular.ttf'
    fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':11,
                       'text.color':'#173046','axes.labelcolor':'#455A69','axes.unicode_minus':False,
                       'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,
                       'xtick.major.size':0,'ytick.major.size':0,'xtick.color':'#42546A','ytick.color':'#42546A',
                       'figure.facecolor':'#FFFFFF','pdf.fonttype':42})
    ink='#173046';teal='#008675';slate='#486D99';warm='#C05B2A';gray='#7C899B'
    base=[r for r in records if not r['seed']]
    lead=base[0]
    fig=plt.figure(figsize=(14.8,7.9))
    fig.text(.046,.918,'无分叉周期训练  /  校准集选出的配置',fontsize=22)
    fig.text(.046,.861,f"U = 10M     训练预算 1e18 FLOPs     {len(base)} 组超参数     {len(records)-len(base)} 次换种子复核     全量联合拟合",color='#51697D',fontsize=12)
    left=fig.add_axes([.225,.218,.324,.521])
    right=fig.add_axes([.644,.218,.314,.521])
    top=base[:10]
    labels=[]
    for i,r in enumerate(top):
        label=f"D{r['depth']}    {r['lr']:.2f}    {r['wd']:.2f}    {r['start']:>3}    {r['n']}+{r['m']}"
        labels.append(label)
        left.axhline(i,c='#EEF2F5',lw=.9,zorder=1)
        left.scatter(r['validation_nll'],i,c=teal if i==0 else slate,s=60,zorder=4,edgecolors='white')
        left.annotate(f"{r['validation_nll']:.6f}",(r['validation_nll'],i),xytext=(7,0),textcoords='offset points',va='center',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',pad=.4))
    left.set_yticks(range(len(top)),labels=labels)
    left.set_ylim(len(top)-.5,-.5)
    vals=[r['validation_nll'] for r in top]+[M2,branch]
    spread=max(.014,max(vals)-min(vals))
    left.set_xlim(min(vals)-.06*spread,max(vals)+.34*spread)
    left.set_xlabel('验证 NLL，越低越好',labelpad=8)
    left.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    left.axvline(M2,color=warm,ls='--',lw=1.25)
    left.axvline(branch,color=gray,ls=':',lw=1.4)
    fig.text(.046,.788,'校准排名前十    /    深度、LR、WD、前缀整轮数、n+m',fontsize=13)
    xs=[];ys=[]
    for r in base:
        frac=100*r['start']/r['epochs']
        xs.append(frac);ys.append(r['validation_nll'])
    for d in sorted({r['depth'] for r in base}):
        ix=[i for i,r in enumerate(base) if r['depth']==d]
        right.scatter([xs[i] for i in ix],[ys[i] for i in ix],c={8:'#9965A4',9:teal,10:slate,11:'#BC873C',12:gray}[d],
                      s=40,label=f'D{d}',alpha=.85,edgecolors='white',zorder=4)
    right.scatter(xs[0],ys[0],s=145,facecolors='none',edgecolors=ink,linewidths=1.15,zorder=5)
    right.axhline(M2,color=warm,ls='--',lw=1.25)
    right.axhline(branch,color=gray,ls=':',lw=1.4)
    right.grid(axis='y',c='#E8EDF3',lw=.8)
    right.set_xlabel('开始周期训练时已完成的整轮占比（%）',labelpad=8)
    right.set_ylabel('验证 NLL',labelpad=8)
    right.legend(ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.03),fontsize=9,handletextpad=.15,columnspacing=.7)
    right.set_ylim(min([M2,branch]+ys)-.003,max(ys)+.007)
    right.set_xlim(min(xs)-6,max(xs)+6)
    fig.text(.644,.788,'候选配置分布    /    圆环标出校准首选',fontsize=13)
    fig.text(.046,.087,f'橙色虚线    独立 M=2  {M2:.6f}',color=warm,fontsize=11)
    fig.text(.297,.087,f'灰色点线    共享主干分叉  {branch:.6f}',color='#586C80',fontsize=11)
    fig.text(.046,.04,'只画 seed 0。不同点可能同时改变多项参数，右图用于观察搜索覆盖。各组先在校准集上拟合权重并排序，验证集用于报告结果。',color='#52677B',fontsize=10)
    for ext in ('png','pdf'):
        fig.savefig(DEST/('search.'+ext),dpi=145)
    plt.close(fig)
    paired={(r['n'],r['m'],r['seed']):r['validation_nll'] for r in records
            if params(r)[:4]==(9,130,65,113)}
    patterns=[(1,2),(2,2),(2,3)]
    if any((n,m,s) not in paired for n,m in patterns for s in range(3)):
        return
    fig=plt.figure(figsize=(10,5.8))
    ax=fig.add_axes([.125,.205,.73,.54])
    fig.text(.06,.89,'同一训练种子下，2+3 的验证 NLL 都更低',fontsize=19)
    fig.text(.06,.815,'D9     LR 1.30×     WD 0.65×     113.248 轮后开始周期训练     每条线连接同一个种子的三种方案',color=gray)
    x=np.arange(3)
    ax.set_xticks(x,['1+2','2+2','2+3'])
    ax.set_xlim(-.18,2.30)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    ax.grid(axis='y',c='#E8EDF3',lw=.8)
    ax.axhline(M2,color=warm,ls='--',lw=1.2)
    ax.set_ylabel('验证 NLL',labelpad=11)
    vals=np.array([[paired[n,m,s] for n,m in patterns] for s in range(3)])
    for s,color in enumerate((teal,slate,'#916398')):
        ax.plot(x,vals[s],color=color,marker='o',ms=7,lw=1.8)
        ax.text(2.055,vals[s,-1],f'seed {s}',c=color,va='center',
                bbox=dict(facecolor='white',edgecolor='none',pad=.5))
        for i,v in enumerate(vals[s]):
            ax.annotate(f'{v:.6f}',(i,v),xytext=(0,9 if s!=1 else -19),textcoords='offset points',ha='center',color=color)
    ax.set_ylim(vals.min()-.003,vals.max()+.0035)
    fig.text(.06,.065,f'橙色虚线为 M=2 的单次结果 {M2:.6f}。三种方案的跨种子均值从左到右为 '+ '、'.join(f'{v:.6f}' for v in vals.mean(axis=0))+'。',color='#52677B',fontsize=10)
    fig.savefig(DEST/'seeds.png',dpi=145)
    plt.close(fig)

if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID']
    rec=ledger(); charges=read(STATUS)
    rs=rows(rec['jobs'])
    components(rs)
    branch,repeats=compare(rs,'full')
    plot(rs,branch)
    if sys.argv[1:] == ['final']:
        assert rec['jobs'].keys()==charges.keys() and all(x['state'] in END for x in charges.values())
        table(rec,charges,rs)
    print('RESULTS',len(rs),rs[0]['key'],rs[0]['validation_nll'],len(repeats),flush=True)
