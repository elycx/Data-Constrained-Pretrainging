"""All q=0.8 runs in calibration order, with paired differences against tuned q=1."""
import os
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
import numpy as np
from audit import interval

assert os.environ['SLURM_JOB_ID']
rep=Path(__file__).resolve().parents[1]
out=rep/'outputs/q08_tune'
summary=json.loads((out/'summary.json').read_text())
ref=summary['linear']
results=summary['scores']
assert len(results)==16 and summary['new']==12
font=rep/'report/assets/NotoSansSC-Regular.ttf'
fontManager.addfont(str(font))
ink,muted,teal,purple='#172F3D','#526B7B','#00766C','#8253AC'
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':11,
    'text.color':ink,'xtick.color':muted,'axes.labelcolor':muted,'xtick.major.size':0,
    'axes.unicode_minus':False,'pdf.fonttype':42,
    **{'axes.spines.'+k:False for k in ['left','right','bottom','top']}})
def rows(folder,entry):
    z=np.array(json.loads((folder/entry['key']/'rows.json').read_text()))
    assert z.shape==(4882,) and abs(z.mean()-entry['val'])<1e-9
    return z
reference=rows(out.parent/'q1_joint',ref)
fig=plt.figure(figsize=(13,8.5),facecolor='white')
fig.text(.045,.937,'固定 q = 0.8 调参后，验证损失与 q = 1 相差多少？',fontsize=20)
fig.text(.045,.89,f'按校准 NLL 从低到高排列。右图为各组验证 NLL 减去调优后的 q = 1 基线（{ref["val"]:.6f}），越靠左越好。',color=muted,fontsize=12)
left=fig.add_axes([.036,.179,.55,.625])
right=fig.add_axes([.61,.179,.347,.625])
cols=[.065,.195,.292,.38,.46,.55,.723,.911]
left.set_xlim(0,1)
left.axis('off')
for x,title in zip(cols,['作业','LR','WD','A','y','decay','校准 NLL','验证 NLL']):
    left.text(x,1.042,title,ha='center',va='center',color=muted,transform=left.transAxes)
right.text(.5,1.042,'验证 NLL 差值  × 1,000',transform=right.transAxes,ha='center',va='center',color=muted)
for ax in (left,right):
    ax.set_ylim(len(results)-.5,-.5)
    ax.axhspan(-.5,.5,color='#DAF2ED',lw=0)
    for i in range(2,len(results),2):
        ax.axhspan(i-.5,i+.5,color='#F1F5F8',lw=0)
right.axvline(0,color=purple,lw=1.5)
right.set_yticks([])
right.grid(axis='x',color='#DFE7ED',lw=.7)
right.set_axisbelow(True)
for i,r in enumerate(results):
    old=r['source']=='old'
    color=muted if old else teal
    data=[r['job']]+[f'{r[k]:.2f}' for k in ('lr','wd','A','y')]+[str(r['decays']),f'{r["cal"]:.6f}',f'{r["val"]:.6f}']
    for j,(x,s) in enumerate(zip(cols,data)):
        left.text(x,i,s,ha='center',va='center',color=color if j==0 or i==0 else ink,fontsize=10.5)
    diff=1000*(rows(out.parent/'u10_power_third' if old else out,r)-reference)
    lo,hi=interval(diff,32)
    right.plot([lo,hi],[i,i],color=color,lw=2.2,solid_capstyle='round')
    right.scatter(diff.mean(),i,facecolor='white' if old else color,edgecolor=color,s=36,lw=1.7,zorder=3)
right.set_xlim(min(-.28,right.get_xlim()[0]),right.get_xlim()[1])
fig.text(.045,.093,'首行按校准集选出。实心点为新增实验，空心点为历史实验，紫线为 q = 1 基线。',color=ink)
fig.text(.045,.05,'U = 10M   /   D9   /   C ≈ 1e18   /   seed 0      横线为验证文本分块配对自助抽样 95% 区间，未覆盖训练种子和调参波动。',color=muted)
fig.savefig(out/'comparison.png',dpi=130)
fig.savefig(out/'comparison.pdf')
print('VERIFIED',len(results),'trajectories',summary['selected']['job'])
