from plot import *
root=dest/'verified'
ys={}
rows={}
for k in palette:
    raw=read(root/(k+'.json'))
    assert [r['epoch'] for r in raw]==list(range(161,227))
    assert max(r['gap'] for r in raw)<=1e-7
    rows[k]=raw
    ys[k]=np.r_[np.full(160,np.nan),[r['val'] for r in raw]]
    assert round(ys[k][-1],6)==round(allruns[k][0]['validation_nll'],6)
assert len(set(y[160] for y in ys.values()))==1
for e in [161,162,169,171,173,177,181,189,193,194,199,202,204,206,207,209,211,215,220,226]:
    print(e,*['%.6f'%y[e-1] for y in ys.values()])
for k in ['once11','once177','once162','keep']:
    dy=ys['twice']-ys[k]
    print('twice minus',k,'at 193,194,226',dy[192],dy[193],dy[-1],'permanently lower from',np.where(dy>=0)[0][-1]+2)
def make():
    keys=['keep','once162','once177','once11','twice']
    f=canvas('Ensemble validation NLL by training epoch','FineWeb 10M   /   D9   /   seed 0     •     Each point uses only snapshots 1 to t, with weights refit on calibration data.',keys)
    ticks=(161,169,177,185,194,202,210,218,226)
    a=axes(f,[.075,.475,.825,.29],'A    All five runs   ·   lower is better',160.5,226.5,ticks)
    lines(a,ys,keys,mask=x>=161)
    a.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    a.set_ylim(min(v[-1] for v in ys.values())-.0014,ys['keep'][160]+.001)
    for k in keys:
        e=226;v=ys[k][-1]
        a.scatter([e],[v],color=palette[k],s=20)
    for k in ['keep','twice']:a.annotate('%.6f'%ys[k][-1],(226,ys[k][-1]),xytext=(7,0),textcoords='offset points',color=palette[k],va='center',weight='bold',size=10)
    b=axes(f,[.075,.11,.825,.245],'B    Two events minus one at (162, 11)   ·   negative values favor the second event',160.5,226.5,ticks,event=(162,194))
    delta=1000*(ys['twice']-ys['once11'])
    b.axhline(0,c='#677e96',lw=.9)
    b.fill_between(x,delta,0,where=delta<=0,interpolate=True,color='#e2f1ff')
    b.fill_between(x,delta,0,where=delta>=0,interpolate=True,color='#fce8d6')
    b.plot(x,delta,lw=2.1,c=palette['twice'],marker='o',ms=3.1)
    b.annotate('%.3f'%delta[-1],(226,delta[-1]),xytext=(8,0),textcoords='offset points',color=palette['twice'],va='center',weight='bold')
    b.set_ylabel('Δ NLL  ×  1,000',size=10)
    f.text(.075,.022,'Epoch   ·   labels give epoch / update for each one-step β = 0 event. All runs share the same checkpoint through epoch 161.',size=10,color='#475569')
    save(f,'ensemble')
make()
