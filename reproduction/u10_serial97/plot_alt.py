"""Compare epoch-end NLL and calibration weights for the two constant-frequency schedules."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image
out=Path(__file__).resolve().parents[1]/'outputs'
dest=out/'serial97_alt50'
dirs=[dest,out/'serial97_alt50_epoch']
trials=[list(csv.DictReader((d/'epochs.csv').open())) for d in dirs]
colors=['#006fa7','#c25218']
x=np.arange(1,226)
y=[np.array([float(v['val']) for v in rows]) for rows in trials]
w=[np.array([float(v['weight']) for v in rows]) for rows in trials]
assert all(len(rows)==225 for rows in trials)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#142841','axes.labelcolor':'#475569','xtick.color':'#475569','ytick.color':'#475569','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c5cfdc','axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':8,'ytick.major.pad':7})
f=plt.figure(figsize=(11.4,7.3),dpi=115)
f.text(.085,.93,'One update or one full stable epoch at β = 0?',size=19,weight='bold')
f.text(.085,.883,'D9   /   FineWeb 10M   /   A = 0.5, q = 0   /   54 pairs of stable and decay epochs after the join',color='#475569')
def panel(rect,title,ticks,xlim):
    a=f.add_axes(rect)
    a.set_title(title,loc='left',fontsize=12,pad=11,weight='bold')
    a.set_xticks(ticks);a.set_xlim(*xlim);a.grid(axis='y',color='#dfe6ed')
    return a
a=panel([.085,.48,.39,.26],'A    First 14 decay snapshots',[119,125,131,137,143],(118,146))
b=panel([.565,.48,.40,.26],'B    Remaining decay snapshots',[147,165,185,205,225],(146,226))
c=panel([.085,.095,.88,.235],'C    Cumulative weight of second-stage snapshots in the final ensemble',[117,129,141,153,165,177,189,201,213,225],(117,225))
for i in range(2):
    for ax,mask in [(a,(x>=119)&(x<=145)&(x%2==1)),(b,(x>=147)&(x%2==1))]:
        ax.plot(x[mask],y[i][mask],color=colors[i],marker='o',ms=3.4,lw=1.85,label=['1 update at β = 0','29 updates at β = 0'][i])
    c.plot(x,np.cumsum(w[i]*(x>=118)),color=colors[i],lw=2,drawstyle='steps-post')
a.set_ylabel('Validation NLL')
c.yaxis.set_major_formatter(PercentFormatter(1))
c.set_xlabel('Epoch')
f.legend(*a.get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.075,.784),ncol=2,frameon=False)
f.savefig(dest/'duration.png')
with Image.open(dest/'duration.png') as im:
    im.convert('RGB').quantize(colors=192,dither=Image.Dither.NONE).save(dest/'duration.png',optimize=True)
