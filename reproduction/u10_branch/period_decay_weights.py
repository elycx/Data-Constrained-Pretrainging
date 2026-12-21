"""Summarize and plot exact simplex weights without refitting or thresholding them."""
from pathlib import Path
import csv,json,os,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/outputs/u10_periodic_decay'
OLD=OUT.parent/'u10_periodic_2h'
FONT=ROOT/'reproduction/report/assets/NotoSansSC-Regular.ttf'
fontManager.addfont(str(FONT))
ink,muted,green,blue,ochre,grid='#152E43','#4F6577','#007F73','#4F74AF','#CC712F','#E0E8ED'
plt.rcParams.update({'font.family':FontProperties(fname=FONT).get_name(),'font.size':11,
                     'text.color':ink,'axes.labelcolor':muted,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,
                     'xtick.major.size':0,'ytick.major.size':0,'xtick.color':muted,'ytick.color':muted,
                     'figure.facecolor':'#FFFFFF','pdf.fonttype':42})
def read(p):
    return json.loads(p.read_text())
def write(name,rows):
    file=OUT/name
    tmp=file.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    tmp.replace(file)

def load():
    pos,details,summary,groups=[],[],[],[]
    for new,n,m in [(0,2,2),(0,2,3),(1,2,3),(1,2,1),(1,4,1),(1,4,2),(1,8,1),(1,4,0)]:
        folder=(OUT if new else OLD)/f'd9_l140_w60_p113_n{n}_m{m}'
        if not (folder/'result.json').is_file():continue
        src='new' if new else 'old'
        obj=read(folder/'result.json')
        c=obj['config']
        assert (c['depth'],c['lr'],c['wd'],c['start'],c['epochs'],c['seed'],c['n'],c['m'])==(9,1.4,.6,113,226,0,n,m)
        w=np.array(obj['weights'])
        assert len(w)==226 and min(w)>=0 and abs(w.sum()-1)<1e-9 and obj['gap']<=1e-7
        label=f'{n}+{m}'
        key=dict(source=src,pattern=label,job=obj['job'])
        phase=[]
        for i,x in enumerate(w):
            j=(i-113)%(n+m)
            role='prefix' if i<113 else ('decay' if j<n else 'stable')
            p=role if i<113 or not m else ('D'+str(j+1) if j<n else 'S'+str(j+1-n))
            assert obj['ids'][i]==role+'-'+str(i+1)
            phase.append(p)
            details.append(dict(**key,anchor=i+1,role=role,position=p,weight=x,above_1e_10=int(x>1e-10)))
        phase=np.asarray(phase)
        for p in dict.fromkeys(phase):
            ws=w[phase==p]
            pos.append(dict(**key,position=p,count=len(ws),above_1e_10=int(sum(ws>1e-10)),mass=ws.sum(),
                            mean_all=ws.mean(),max_weight=ws.max()))
        ranked=np.sort(w)[::-1]
        row=dict(**key,validation_nll=obj['validation_nll'],fitted=len(w),positive=int(sum(w>0)),above_1e_10=int(sum(w>1e-10)),
                 prefix=obj['mass']['prefix'],decay=obj['mass']['decay'],stable=obj['mass']['stable'],
                 max_anchor=int(w.argmax()+1),max_weight=w.max(),top10=ranked[:10].sum(),top20=ranked[:20].sum(),
                 reach_50pct=int(np.searchsorted(ranked.cumsum(),.5)+1),reach_90pct=int(np.searchsorted(ranked.cumsum(),.9)+1),
                 inverse_sum_squares=1/(w@w))
        assert abs(w[:113].sum()-row['prefix'])<1e-10
        summary.append(row)
        groups.append((row,w,phase))
    assert len(groups)==(8 if sys.argv[1]=='final' else 6)
    write('weight_summary.csv',summary)
    write('weight_positions.csv',pos)
    write('weight_details.csv',details)
    return groups

def plot(groups):
    rows=len(groups)
    height=2.6+1.04*rows
    fig=plt.figure(figsize=(15.6,height))
    def label(x,y,s,**kwargs):
        fig.text(x,1-y/height,s,va='center',**kwargs)
    label(.038,.40,'每个快照在最终预测中占多少权重？',fontsize=21)
    label(.038,.91,'D9     LR 1.40×     WD 0.60×     第 113.248 轮后开始循环     所有 226 个快照联合拟合     seed 0',fontsize=11,color=muted)
    for x,txt,color in [(.041,'前缀',blue),(.107,'decay',green),(.179,'周期内 stable',ochre)]:
        fig.add_artist(Rectangle((x,1-1.40/height),.009,.14/height,color=color,transform=fig.transFigure))
        label(x+.014,1.33,txt,fontsize=10,color=muted)
    label(.337,1.33,'柱高为单个快照的权重，纵轴从 0 到 6%',fontsize=10,color=muted)
    label(.696,1.33,'前缀',color=blue,ha='center')
    label(.777,1.33,'decay',color=green,ha='center')
    label(.854,1.33,'最大十项',color=muted,ha='center')
    label(.943,1.33,'验证 NLL',color=muted,ha='center')
    for i,(r,w,p) in enumerate(groups):
        top=1.59+i*1.04
        center=top+.40
        a=fig.add_axes([.145,1-(top+.79)/height,.50,.79/height])
        idx=np.arange(1,227)
        a.axvspan(.5,113.5,color='#F0F5FB')
        a.axvspan(113.5,226.5,color='#F1F8F6')
        a.axvline(113.5,color='#8CA4AF',lw=.9,ls='--')
        a.axhline(3,color=grid,lw=.6)
        colors=[blue if t=='prefix' else ochre if t.startswith('S') else green for t in p]
        a.bar(idx,w*100,width=.81,color=colors)
        a.set_ylim(0,6);a.set_xlim(.5,226.5)
        a.set_yticks([0,3,6],['0','3%','6%'],fontsize=8)
        a.set_xticks([1,28,56,85,113,141,169,198,226] if i==rows-1 else [])
        a.tick_params(axis='x',labelsize=9)
        if i==rows-1:a.set_xlabel('快照序号',fontsize=10)
        label(.039,center-.13,r['pattern']+('  上轮' if r['source']=='old' else '  本轮'),fontsize=13)
        label(.039,center+.17,f"{r['above_1e_10']} / 226",fontsize=10,color=muted)
        for xx,k,col in [(.696,'prefix',blue),(.777,'decay',green),(.854,'top10',ink)]:
            label(xx,center,f"{r[k]:.2%}",ha='center',color=col)
        label(.943,center,f"{r['validation_nll']:.6f}",ha='center',color=ink)
    label(.04,height-.21,'左侧为权重大于 1e-10 的快照数 / 拟合总数。周期内 stable 总权重接近零，橙色柱在此尺度下不可见。本轮使用同一份重建前缀，上轮为相同超参数的独立训练。',fontsize=10,color=muted)
    for ext in ['png','pdf']:fig.savefig(OUT/('weights.'+ext),dpi=140)
    plt.close(fig)

if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID']
    groups=load()
    plot(groups)
    print('PLOTS',len(groups),sum(len(g[1]) for g in groups))
