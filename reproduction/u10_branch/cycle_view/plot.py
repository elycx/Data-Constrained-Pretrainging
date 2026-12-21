"""Export the per-cycle overview as an aligned, print-friendly figure."""
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
from matplotlib.patches import Rectangle
from serve import export,OUT,HERE

def draw(items):
    font=HERE.parents[1]/'report/assets/NotoSansSC-Regular.ttf'
    fontManager.addfont(str(font))
    ink,gray,teal,blue,amber='#152d38','#556c76','#007f71','#496f9c','#bb651d'
    plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':11,'pdf.fonttype':42,
                        'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,
                        'ytick.major.size':0,'xtick.major.size':0,'text.color':ink,'xtick.color':gray,'ytick.color':gray})
    rows=[s for s in items if s['ready']]
    H=2.8+len(rows)*.98
    fig=plt.figure(figsize=(14.2,H))
    def txt(x,y,st,**kwargs):
        fig.text(x,1-y/H,st,va='center',**kwargs)
    txt(.037,.36,'每个周期在最终预测中占多少权重？',fontsize=21)
    txt(.037,.86,'D9    LR 1.40×    WD 0.60×    前缀 113.248 轮    后缀 113 轮    226 个快照联合拟合    seed 0',color=gray)
    for x,label,col in [(.04,'上轮',blue),(.11,'本轮',teal),(.18,'末尾残段',amber)]:
        fig.add_artist(Rectangle((x,1-1.34/H),.009,.13/H,transform=fig.transFigure,facecolor=col))
        txt(x+.013,1.27,label,color=gray,fontsize=10)
    txt(.28,1.27,'每行独立纵轴，柱宽对应轮数，虚线为完整周期均值',color=gray,fontsize=10)
    for j,s in enumerate(['首周期','中段均值','末个完整周期','残段']):
        txt(.665+.092*j,1.27,s,ha='center',color=gray,fontsize=10)
    for i,s in enumerate(rows):
        col=blue if s['source']=='上轮' else teal
        t=1.58+i*.98
        a=fig.add_axes([.139,1-(t+.74)/H,.464,.74/H])
        cycles=s['cycles']
        full=[c['mass'] for c in cycles if c['full']]
        mid=full[len(full)//3:(2*len(full)+2)//3]
        tail=cycles[-1]
        assert not tail['full']
        top=int(max(c['mass'] for c in cycles)*100*1.06+1)
        a.set_xlim(0,113)
        a.set_ylim(0,top)
        a.set_facecolor('#f6f8f9')
        a.axhline(s['avg']*100,color=gray,linestyle=(0,(4,3)),lw=.9,zorder=3)
        for c in cycles:
            a.bar(c['first']-114+.13,100*c['mass'],width=c['last']-c['first']+.74,align='edge',
                  color=col if c['full'] else amber)
        a.set_yticks([0,top],['0',f'{top}%'],fontsize=8)
        a.set_xticks([])
        if i==len(rows)-1:
            a.set_xticks([0,28,56,85,113],['0','28','56','85','113'],fontsize=9)
            a.set_xlabel('进入周期训练后的轮数',fontsize=10,color=gray)
        txt(.038,t+.2,s['label']+'  '+s['source'],fontsize=13,color=col)
        txt(.038,t+.53,f"{s['full']} 个完整"+('周期' if s['m'] else '分组'),color=gray,fontsize=9)
        for j,v in enumerate((full[0],sum(mid)/len(mid),full[-1],tail['mass'])):
            txt(.665+.092*j,t+.38,f'{v:.2%}',ha='center',color=amber if j==3 else ink,fontsize=12)
    txt(.038,H-.24,'各柱为该周期内所有快照的系数之和，分母含前缀。中段取完整周期中间约三分之一。4+0 为连续 decay，每 4 轮划为一组。',color=gray,fontsize=10)
    for ext in ['png','pdf']:
        fig.savefig(OUT/('cycles.'+ext),dpi=128)
    plt.close(fig)

if __name__=='__main__':
    assert os.getenv('SLURM_JOB_ID')
    draw(export())
