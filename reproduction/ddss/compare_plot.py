"""Draw the fixed-compute comparison and training-length trajectory from verified scores."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from spec import ROOT, OUT, read

font=ROOT/'reproduction/report/assets/NotoSansSC-Regular.ttf'
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                     'axes.unicode_minus':False, 'font.size':12})
result=read(OUT/'final.json')
anchors=read(OUT/'anchors.json')
winner=result['winner']
p=read(OUT/winner/'trial.json')['params']
rows=result['comparison']
keys=['archived_M1','matched_linear','original_ddss','tuned_ddss']
labels=['旧 M=1 存档','同前缀线性 M=1','未调参 2D + 2S','调参 2D + 2S']
colors=['#795799','#65798C','#D5672D','#006D68']
markers=['D','o','^','s']
dark='#122D42'
muted='#496278'
fig=plt.figure(figsize=(16,9.6))
def txt(x,y,s,size=12,c=dark,ha='left'):
    fig.text(x,y,s,ha=ha,va='center',color=c,fontsize=size)
def rule(y):
    fig.add_artist(Line2D([.045,.955],[y,y],transform=fig.transFigure,color='#DAE3E9'))
def panel(box):
    a=fig.add_axes(box)
    for s in a.spines.values():s.set_visible(False)
    a.grid(axis='y',lw=.8,color='#DBE4ED')
    a.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
    a.tick_params(length=0,pad=8,labelsize=11,colors=muted)
    return a
def curve(ax,x,y,i):
    ax.plot(x,y,marker=markers[i],color=colors[i],ms=7,lw=2.5 if i==3 else 1.9,
            linestyle='--' if i==0 else '-',mec='white',mew=.7)
txt(.045,.947,'2D + 2S 调参前后的验证 NLL',25)
txt(.955,.946,'本轮实验    /    U = 20M    /    D13    /    seed 0',14,muted,'right')
txt(.046,.891,'单轨迹训练，前缀固定为 35 轮。按前缀后第 96 轮的校准 NLL 选定 '+winner+'，再续训至总预算。验证 NLL 越低越好。',13,muted)
rule(.851)
for i,x in enumerate([.068,.293,.525,.757]):
    fig.add_artist(Line2D([x,x+.028],[.802,.802],transform=fig.transFigure,color=colors[i],lw=2.2,ls='--' if i==0 else '-'))
    fig.add_artist(Line2D([x+.014],[.802],transform=fig.transFigure,marker=markers[i],ms=6,color=colors[i]))
    txt(x+.038,.802,labels[i],13,colors[i])
txt(.052,.731,'固定训练算力 3 × $10^{18}$ FLOPs',16)
txt(.543,.731,'不限制推理预算，使用全部衰减末端快照',16)
a=panel([.094,.342,.364,.331])
b=panel([.585,.342,.36,.331])
for i,k in enumerate(keys):
    curve(a,[r['I']/1e9 for r in rows[:-1]],[r[k] for r in rows[:-1]],i)
a.set_xticks([r['I']/1e9 for r in rows[:-1]])
a.set_xlabel('推理算力 I（GFLOPs/token）',color=muted,labelpad=10)
x=[28,60,96,113+6340/9766]
for i,name in enumerate(('linear','original',winner),1):
    y=[]
    for n in ['28','60','96']:
        point=anchors[name][n] if name in anchors else read(OUT/name/f'result_{n}.json')['unlimited']
        y.append(point['validation_nll'])
    curve(b,x,y+[rows[-1][keys[i]]],i)
b.set_xticks(x,['28','60','96','113.65'])
b.set_xlabel('共享前缀后的训练轮次（epoch）',color=muted,labelpad=10)
rule(.241)
for i,x0 in enumerate([.05,.357,.66],1):
    txt(x0,.196,labels[i]+'    /    I = ∞',12,colors[i])
    txt(x0,.14,f"{rows[-1][keys[i]]:.6f}",22,colors[i])
txt(.05,.073,'左图按每档推理预算贪心选快照并拟合权重。旧 M=1 为历史网格的校准集首选，原始预测未保留，无法直接重算无限预算分数。',11,muted)
txt(.05,.037,'右图用同一个前缀重跑两组对照。最终线性方案有 113 个候选快照，2D + 2S 有 57 个。权重仅在校准集上拟合。',11,muted)
fig.savefig(OUT/'comparison.png',dpi=180)
fig.savefig(OUT/'preview.png',dpi=75)
