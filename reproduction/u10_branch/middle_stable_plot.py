"""Compare matched checkpoints around the change to the 40% experiment."""
import os,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
import numpy as np
assert os.environ['SLURM_JOB_ID']
rep=Path(__file__).resolve().parents[1]
out=rep/'outputs/u10_periodic_starts/middle_stable'
font=rep/'report/assets/NotoSansSC-Regular.ttf'
fontManager.addfont(str(font))
ink,gray,green,purple='#172F3D','#546877','#00796E','#7355B8'
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':11,
        'text.color':ink,'xtick.color':gray,'ytick.color':gray,'axes.labelcolor':gray,
        'xtick.major.size':0,'ytick.major.size':0,'axes.unicode_minus':False,
        **{'axes.spines.'+k:False for k in ['left','right','bottom','top']}})
def load(k,name='complete'):
    return json.loads((out/k/(name+'.json')).read_text())
def nll(k):
    s=load('common')['snapshots']+load(k)['snapshots']
    assert [t['anchor'] for t in s]==list(range(69,227))
    return np.array([t['val']['nll'] for t in s])
fig=plt.figure(figsize=(12.6,6.9),facecolor='white')
fig.text(.068,.923,'40% 起点   /   把第 12–17 个周期改为连续 stable',fontsize=19)
fig.text(.068,.864,'两组共享第 145 个快照的模型与优化器状态。阴影内为改动区间，第 176 个快照起恢复 2+3。',fontsize=11,color=gray)
x=np.arange(69,227)
s,c=nll('stable'),nll('control')
assert np.array_equal(s[:77],c[:77])
ax=fig.add_axes([.086,.513,.872,.252])
ax.set(xlim=(130,227),ylim=(4.452,4.85),xticks=[130,140,146,155,165,175,185,195,205,215,226],ylabel='单快照验证 NLL')
ax.axvspan(145.5,175.5,color='#E6F3F0')
ax.grid(axis='y',color='#dce5ea',lw=.7)
for a,col,txt,pos,k in [(c,purple,'连续 2+3',.083,'control'),(s,green,'中段 stable',.503,'stable')]:
    ax.plot(x,a,lw=1.65,color=col)
    val=load(k,'result')['validation_nll']
    fig.text(pos,.797,f'━  {txt}      Ensemble NLL  {val:.6f}',color=col,fontsize=12)
ax.plot(x[x<=145],s[x<=145],c=gray,lw=1.7)
for pos,left in [(0,.086),(1,.566)]:
    ix=(x>=176)&((x-176)%5==pos)
    assert (s[ix]<c[ix]).all()
    a=fig.add_axes([left,.146,.392,.227])
    a.grid(axis='y',color='#dce5ea',lw=.7)
    a.set(xlim=(174,228),xticks=[176+pos,186+pos,196+pos,206+pos,216+pos] + ([] if pos else [226]))
    lo=4.497 if pos else 4.479
    a.set_ylim(lo,lo+.018)
    a.set_yticks(np.arange(lo+.002,lo+.018,.004))
    a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.3f'))
    for v,col in [(c,purple),(s,green)]:
        a.plot(x[ix],v[ix],marker='o',ms=4.6,lw=1.6,color=col)
    fig.text(left,.401,f'恢复后的第 {pos+1} 个 decay 位置  ·  平均降低 {(c[ix]-s[ix]).mean():.6f}',fontsize=12)
fig.text(.086,.044,'横轴为快照编号，纵轴为单快照验证 NLL，越低越好。恢复后的 21 对 decay 快照都在相同编号处比较。',color=gray)
fig.savefig(out/'comparison.png',dpi=135)
