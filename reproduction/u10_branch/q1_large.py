"""Extend the frozen planner to D13 and D14 for 20M, 2e18 only."""
import q1_extra
from q1_joint import *
from q1_joint import config as standard
import q1_joint as q
def config(label,d,l,w,A,y):
    if d<=12:return standard(label,d,l,w,A,y)
    assert label=='double'
    u,C=BUDGET[label]
    assert 13<=d<=14 and 65<=l<=195 and 30<=w<=130 and 20<=A<=100 and 0<=y<=75
    arch=model(d);n=arch['N']
    E=math.ceil(u/2048)
    rows=C//arch['row_flops']
    m,lead=divmod(rows,E)
    R=m+lead*2048/u
    elr=3.953e4*u**-1.0141*n**.2735*R**.1199
    wd=107.5*u**-.8702*n**.3978*R**.6600
    warm=math.ceil((200-math.ceil(lead/240))/math.ceil(E/240))
    assert lead and m>warm+1
    stages=['prefix']*warm
    total=Fraction(0);count=0
    for i in range(m-warm):
        x=Fraction(i,m-warm-1)
        total+=Fraction(A,100)*max(0,100*x-y)/(100-y)
        dec=total>count
        count+=int(dec)
        assert count==math.ceil(total)
        stages.append('decay' if dec else 'stable')
    start=stages.index('decay')
    reuse=0
    if (label,d,l,w)==('u10',9,140,60):
        reuse=max([0]+[i for i in history.HISTORY if i<=start])
    key=f'{label}_d{d}_l{l}_w{w}_a{A}_y{y}'
    return dict(key=key,label=label,U=u,C=C,depth=d,N=n,lr=l/100,wd=w/100,A=A/100,y=y/100,q=1,
        peak_lr=(elr/wd)*l/100,peak_wd=wd*w/100,base_lr_multiplier=elr/wd,base_wd=wd,transfer_epochs=R,
        seed=0,batch=30,epochs=m,leading=lead,E=E,warm=warm,first=start+1,decays=count,stages=stages,
        rows=rows,flops=rows*arch['row_flops'],reuse=reuse,source=digest(__file__),scorer=digest(SRC/'period2h.py'),
        data=read(data(u).parent/'data_manifest.json'))

if __name__=='__main__':
    if sys.argv[1]=='plan':
        for d in (11,12):
            c=config('double',d,115,85,90,35)
            assert c==read(OUT/c['key']/'config.json')
        for d in (13,14):
            c=config('double',d,115,85,90,35)
            verify(c)
            print(c['key'],c['N'],c['epochs'],c['decays'],c['flops'])
    else:
        with patch.object(q,'config',config):
            q.run(sys.argv[1])
