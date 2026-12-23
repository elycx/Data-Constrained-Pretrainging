from prefix import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter,MultipleLocator
from matplotlib.lines import Line2D
from PIL import Image
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#142841','axes.labelcolor':'#475569','xtick.color':'#475569','ytick.color':'#475569','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c5cfdc','axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':8,'ytick.major.pad':7,'svg.fonttype':'none'})
x=np.arange(1,227)
palette={'keep':'#707d91','once162':'#9655bc','once177':'#d35b12','twice':'#006eae','once11':'#198564'}
labels={'keep':'No β change','once162':'162 / 1','once177':'177 / 1','twice':'162 / 11 + 194 / 11','once11':'162 / 11'}
allruns={k:(r,s) for k,r,s,h in runs()}
singles={k:np.array([s['val']['nll'] for s in v]) for k,(r,v) in allruns.items()}
decay=np.array([s['role']=='decay' for s in allruns['keep'][1]])
ev={'keep':[], 'once162':[162],'once177':[177],'twice':[162,194],'once11':[162]}
def canvas(title,sub,keys):
    f=plt.figure(figsize=(12,8.3),dpi=115,facecolor='white')
    f.text(.075,.945,title,size=20,weight='bold')
    f.text(.075,.905,sub,size=11.5,color='#475569')
    f.legend([Line2D([],[],lw=3,color=palette[k]) for k in keys],[labels[k] for k in keys],loc='upper left',bbox_to_anchor=(.068,.89),ncol=len(keys),columnspacing=2.1,frameon=False,fontsize=11)
    return f
def axes(f,rect,title,xmin=154,xmax=227,ticks=(155,162,170,177,185,194,202,210,218,226),event=(162,177,194)):
    a=f.add_axes(rect)
    a.set_title(title,loc='left',weight='bold',fontsize=12,pad=12)
    a.grid(axis='y',color='#dfe6ed',lw=.8)
    a.set_xticks(ticks)
    a.set_xlim(xmin,xmax)
    for e in event:a.axvline(e,color='#a8b5c3',ls=(0,(3,3)),lw=1,zorder=0)
    return a
def lines(a,ys,keys,mask=x>0,marks=False,dots=False):
    for k in keys:
        y=ys[k]
        a.plot(x[mask],y[mask],c=palette[k],lw=2 if k=='twice' else 1.65,marker='o' if dots else None,ms=3.7,solid_capstyle='round',solid_joinstyle='round')
        if marks:
            for e in ev[k]:a.scatter(e,y[e-1],s=60,c=palette[k],edgecolor='white',linewidth=1.25,zorder=6)
def save(f,stem):
    f.savefig(dest/(stem+'.svg'))
    f.savefig(dest/(stem+'.png'))
    with Image.open(dest/(stem+'.png')) as im:
        im.convert('RGB').quantize(colors=192,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE).save(dest/(stem+'.png'),optimize=True)
    plt.close(f)
def single():
    keys=['keep','once162','once177','twice']
    f=canvas('Checkpoint validation NLL','FineWeb 10M   /   D9   /   seed 0      •      Labels give epoch / update for each one-step Muon β = 0 event.     Lower is better.',keys)
    a=axes(f,[.075,.51,.89,.265],'A    Every epoch end   ·   all four runs share epochs 1–161')
    lines(a,singles,keys,marks=True)
    a.set_ylim(4.44,5.30)
    a.set_yticks([4.5,4.7,4.9,5.1,5.3])
    b=axes(f,[.075,.115,.89,.265],'B    Decay epochs only   ·   same data, with the stable epochs left out')
    lines(b,singles,keys,mask=decay,marks=True,dots=True)
    b.set_ylim(4.40,5.155)
    b.set_yticks([4.5,4.6,4.7,4.8,4.9,5.0,5.1])
    for e,txt,dx,dy in [(162,'4.827',7,3),(177,'4.499',-12,-16),(194,'4.825',7,3),(207,'4.500',-13,-16)]:
        b.annotate(txt,(e,singles['twice'][e-1]),xytext=(dx,dy),textcoords='offset points',color=palette['twice'],weight='bold',fontsize=10)
    f.text(.075,.027,'Epoch  ·  vertical lines mark intervention rounds. Dots in panel A mark affected snapshots. No smoothing.',size=10,color='#475569')
    save(f,'checkpoint')
    with (dest/'checkpoint.csv').open('w',newline='') as g:
        wr=csv.writer(g);wr.writerow(['epoch','role']+list(palette))
        for i in x:wr.writerow([i,allruns['keep'][1][i-1]['role']]+[singles[k][i-1] for k in palette])
def aligned():
    keys=['keep','once11','twice']
    f=canvas('What changes after the second β = 0 step?', 'One vs. two interventions   /   Both treated runs first set β = 0 at epoch 162, update 11.      Lower is better.',keys)
    a=axes(f,[.075,.51,.89,.265],'A    Checkpoint validation NLL   ·   decay epochs only',event=(162,194))
    lines(a,singles,keys,mask=decay,marks=True,dots=True)
    a.set_ylim(4.46,4.875)
    a.set_yticks([4.5,4.6,4.7,4.8])
    b=axes(f,[.075,.115,.89,.265],'B    Weight of each snapshot in the final ensemble',event=(162,194))
    for k in keys:
        ww=np.array(allruns[k][0]['weights'])*100
        b.plot(x,ww,c=palette[k],lw=1.8,marker='o',ms=3)
    b.set_ylim(bottom=-.1)
    b.yaxis.set_major_formatter(FormatStrFormatter('%.1f%%'))
    f.text(.075,.027,'Epoch  ·  Each run calibrates its own weights with all 226 snapshots. The two treated runs share the epoch 161 checkpoint.',size=10,color='#475569')
    save(f,'matched')
if __name__=='__main__':single();aligned()
