"""Regenerate both figures and the two-page vector PDF from the archived summary files."""
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from analyze import ROOT,metrics,fits,delta,vec,ind,ci

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#172D3C',
    'axes.labelcolor':'#30485D','xtick.color':'#3D5264','ytick.color':'#3D5264',
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#BBCBD5','axes.linewidth':.8,'axes.axisbelow':True,
    'pdf.fonttype':42,'svg.fonttype':'none','xtick.major.size':0,'ytick.major.size':0,
    'xtick.major.pad':8,'ytick.major.pad':7,'lines.solid_capstyle':'round'})
ink='#142F42'
slate='#4D6576'
grid='#DDE6EC'
light='#CBDBE5'
blue='#345C92'
green='#008474'
violet='#794DA2'
ochre='#B66321'
pal={'keep':blue,'once11':ochre,'twice':green,'ramp97':blue,'serial97':green,'independent':violet}
label={'keep':'No reset','once11':'First reset only','twice':'Both resets'}
sym={'keep':'o','once11':'s','twice':'D'}
sty={'keep':'-','once11':(0,(3,2)),'twice':'-'}
def frame(title,sub):
    f=plt.figure(figsize=(13.3,6.55),facecolor='white')
    f.text(.041,.916,title,fontsize=19.6,weight='bold',color=ink)
    f.text(.042,.858,sub,fontsize=11.35,color=slate)
    for y in [.824,.134]:
        f.add_artist(Line2D([.042,.967],[y,y],lw=.9,color=grid,transform=f.transFigure))
    return f
def heading(f,x,txt,sub):
    f.text(x,.757,txt,weight='bold',fontsize=13,color=ink)
    f.text(x,.709,sub,color=slate,fontsize=10.35)
def foot(f,x,y):
    f.text(.042,.084,x,color=slate,fontsize=9.6)
    f.text(.042,.04,y,color=slate,fontsize=9.6)
def save(fig,name,pdf):
    fig.savefig(ROOT/(name+'.png'),dpi=174)
    fig.savefig(ROOT/(name+'.svg'))
    pdf.savefig(fig)
    plt.close(fig)

def main(pdf):
    f=frame('How much does the next segment add?',
        'Validation NLL reduction after refitting the ensemble on all available snapshots.  Higher is better.     |     D9  ·  FineWeb 10M  ·  q = 1')
    heading(f,.042,'A    Marginal gain by segment','Same 161-epoch prefix and training schedule')
    heading(f,.532,'B    What accounts for the second-segment gain?',r'Historical schedules differ.  Bars give $G_2$ in 10$^{-3}$ nats / token.')
    f.add_artist(Line2D([.503,.503],[.18,.79],color=grid,lw=.9,transform=f.transFigure))
    a=f.add_axes([.088,.247,.376,.404])
    a.grid(axis='y',color=grid,lw=.85)
    a.set(xlim=(1.65,3.37),ylim=(0,21.0),yticks=[0,5,10,15,20],
          xticks=[2,3],xticklabels=['k = 2    /    162–193','k = 3    /    194–226'])
    a.set_ylabel(r'$G_k$   (10$^{-3}$ nats / token)',labelpad=10,fontsize=11)
    a.set_xlabel('Segment index  /  epochs added',labelpad=7)
    for k,dx in [('keep',0),('once11',-.034),('twice',.034)]:
        m=[metrics['reset_boundaries',k,i] for i in (2,3)]
        x=np.array([2,3])+dx
        v=np.array([r['G'] for r in m])*1000
        err=np.abs(np.array([[r[j]*1000 for r in m] for j in ['low95','high95']])-v)
        a.plot(x,v,marker=sym[k],linestyle=sty[k],lw=2.2,ms=7.1,mec='white',mew=1.1,
               color=pal[k],label=label[k],zorder=4)
        a.errorbar(x,v,yerr=err,fmt='none',capsize=2.0,color=ink,elinewidth=1.05,zorder=6)
        for i in range(2):
            offset={'keep':[(0,-17),(0,-17)],'once11':[(-10,-7),(-9,-11)],'twice':[(6,11),(4,10)]}[k][i]
            a.annotate(f'{v[i]:.2f}',(x[i],v[i]),xytext=offset,textcoords='offset points',color=pal[k],
                       ha='right' if k=='once11' else 'center',fontsize=10.1,weight='bold')
    for k,x,y in [('keep',2.38,7.2),('once11',2.38,11.45),('twice',2.56,16.1)]:
        a.text(x,y,label[k],color=pal[k],ha='center',fontsize=10.5,weight='bold',
               bbox=dict(facecolor='white',edgecolor='none',pad=.8))
    b=f.add_axes([.536,.247,.425,.402])
    b.set(xlim=(0,91),ylim=(-.57,2.76),yticks=[],xticks=[0,20,40,60,80])
    b.grid(axis='x',color=grid,lw=.8)
    for y,k,cut,name,detail in [(2,'ramp97','near_half','Single without reset','113 + 113'),
                              (1,'serial97','true_join','Single with reset','117 + 108'),
                              (0,'independent','near_half','Independent trajectories','113 + 113, seed 0 first')]:
        m=metrics[cut,k,2]
        better=m['improvement_from_better_segment']*1e3
        extra=m['gain_over_better_pool']*1e3
        total=m['G']*1e3
        b.barh(y,better,.37,color=light)
        b.barh(y,extra,.37,left=better,color=pal[k])
        b.text(0,y+.30,name+'   ·   '+detail,color=ink,fontsize=10.35,weight='medium',
               bbox=dict(facecolor='white',edgecolor='none',pad=.4))
        b.text(total+1.45,y,f'{total:.2f}',va='center',weight='bold',color=pal[k],fontsize=10.6)
        if better>9:b.text(better/2,y,f'{better:.2f}',ha='center',va='center',fontsize=9.4,color=ink)
        if extra>9 and better>0:b.text(better+extra/2,y,f'{extra:.2f}',ha='center',va='center',fontsize=9.4,color='white',weight='bold')
        if extra<9:b.annotate(f'{extra:.2f} from pooling',(better+extra/2,y-.18),xytext=(-8,-15),
            textcoords='offset points',ha='right',fontsize=9.3,color=blue,arrowprops={'arrowstyle':'-','color':blue,'lw':.85})
    b.legend(handles=[Patch(color=light,label='Better standalone segment'),Patch(color=ink,label='Further gain from pooling')],
             loc='center left',bbox_to_anchor=(-.018,-.16),ncol=2,columnspacing=1.45,frameon=False,fontsize=9.8,handlelength=1.18)
    foot(f,'A   Resets set Muon β to zero for one update at epoch 162 and/or 194, step 11.  Error bars show paired 95% validation-block intervals.',
         'B   Each run costs about 10¹⁸ training FLOPs.  The independent run has two seeds, so only G₂ is observed.  Schedules differ from panel A.')
    save(f,'segment_gain',pdf)

def recovery(pdf):
    f=frame('The benefit of a reset takes time to appear',
        'Cumulative gain within each segment, measured from its own starting ensemble.  All 330 historical prefix fits were checked.')
    heading(f,.042,'A    First reset','Each run starts at the same validation NLL of 4.312104.')
    heading(f,.531,'B    Second reset','The two previously reset runs start 0.000372 apart.')
    for x,start,end in [(.089,161,193),(.574,193,226)]:
        a=f.add_axes([x,.253,.378,.384])
        a.set(ylim=(0,20 if start==161 else 12),xlim=(start,end+.35))
        a.set_yticks([0,5,10,15,20] if start==161 else [0,3,6,9,12])
        a.set_xticks([161,169,177,185,193] if start==161 else [193,201,209,217,226])
        a.set_ylabel(r'NLL reduction  (10$^{-3}$ nats / token)',labelpad=7)
        a.set_xlabel('Epoch at last included snapshot',labelpad=7)
        a.grid(axis='y',color=grid,lw=.85)
        a.axvspan(start,start+8,facecolor='#EFF4F7',zorder=0)
        a.text(start+4,18.15 if start==161 else 10.9,'First 8\nepochs',va='top',ha='center',color=slate,fontsize=9.6)
        for k in ['keep','once11','twice']:
            xx=np.arange(start,end+1)
            yy=np.array([fits[k][start]['val']-fits[k][i]['val'] for i in xx])*1e3
            a.plot(xx,yy,lw=2.35,linestyle=sty[k],color=pal[k],label=label[k])
            a.plot(xx[-1],yy[-1],marker=sym[k],color=pal[k],mec='white',ms=7,clip_on=False)
        j='keep' if start==161 else 'once11'
        diff=np.array([(fits['twice'][start]['val']-fits['twice'][i]['val'])-
                       (fits[j][start]['val']-fits[j][i]['val']) for i in xx])
        cross=xx[np.flatnonzero(diff<=0)[-1]+1]
        v=(fits['twice'][start]['val']-fits['twice'][cross]['val'])*1e3
        a.plot(cross,v,'o',color=green,mec='white',ms=7)
        a.annotate(f'Epoch {cross}\nGain overtakes '+('no reset' if start==161 else 'one reset'),
            (cross,v),xytext=(start+9.2,14 if start==161 else 8.7),color=ink,fontsize=9.6,
            ha='left',arrowprops={'arrowstyle':'-','color':slate,'lw':.9,'shrinkB':5})
    f.legend(handles=[Line2D([0],[0],color=pal[k],lw=2.4,linestyle=sty[k],marker=sym[k],label=label[k])
                      for k in ['keep','once11','twice']],ncol=3,frameon=False,loc='center',bbox_to_anchor=(.5,.162))
    foot(f,'The first change is at epoch 162, step 11.  The second is at epoch 194, step 11.  Gains use all snapshots through each epoch.',
         'The twice-reset run first stays ahead in absolute NLL at epoch 213.  Its gain since epoch 193 stays ahead of the one-reset run from epoch 214.')
    save(f,'recovery',pdf)

if __name__=='__main__':
    with PdfPages(ROOT/'figures.pdf') as pdf:
        main(pdf)
        recovery(pdf)
