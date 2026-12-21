"""Initial contrasts plus local and crossover proposals selected using calibration only."""
from launch import *

def initial():
    tuned=dict(floor=.14,power=.65,dwd0=.58298,dwd1=.83282,trend=1.1)
    proposals=[
        ('transfer',tuned),('stable LR low',dict(slr=.82)),('stable LR high',dict(slr=1.28)),
        ('stable WD low',dict(swd=.60)),('stable WD high',dict(swd=1.15)),
        ('high floor',dict(floor=.20)),('slow decay',dict(power=.6)),('weak decay WD',dict(dwd0=.49,dwd1=.70)),
        ('low peak',dict(peak=.84)),('high peak',dict(peak=1.28)),
        ('second low',dict(second=.74)),('second high',dict(second=1.28)),
        ('early decay',dict(power=1.55)),('cosine',dict(cosine=1.)),
        ('low floor',dict(floor=.02)),('high decay WD',dict(dwd0=.98,dwd1=1.4)),
        ('stable high LR matched WD',dict(slr=1.32,swd=.676)),
        ('stable low LR matched WD',dict(slr=.78,swd=1.144)),
        ('both LR rising',dict(trend=1.22)),('both LR falling',dict(trend=.78)),
        ('stable low tuned',dict(tuned,slr=.85,swd=.92)),
        ('stable high tuned',dict(tuned,slr=1.22,swd=.67)),
        ('decay WD reverse',dict(dwd0=1.,dwd1=.70)),('late WD',dict(wdtrend=1.32))]
    for i,(label,p) in enumerate(proposals):
        config(f'b{i:02d}',label,p)
    return [f'b{i:02d}' for i in range(len(proposals))]
if __name__=='__main__':
    rows=ledger()
    for i,name in enumerate(initial()[:8]):
        if not any(r['trial']==name for r in rows):
            submit(rows,name,'28',68,'gpu' if i<6 else 'dev')

def refinement(index,ordered):
    import random
    rng=random.Random(56319+index)
    best=ordered[0]
    p=best['params']
    def limit(v,a,b):
        return round(max(a,min(b,v)),5)
    options=[
        dict(slr=limit(p['slr']*.90,.60,1.45)),
        dict(slr=limit(p['slr']*1.10,.60,1.45)),
        dict(swd=limit(p['swd']*.82,.38,1.48)),
        dict(swd=limit(p['swd']*1.16,.38,1.48)),
        dict(floor=limit(p['floor']+.068,.025,.40)),
        dict(floor=limit(p['floor']-.055,.025,.40)),
        dict(power=limit(p['power']*.76,.35,1.75)),
        dict(second=.86),dict(second=1.14),
        dict(dwd0=round(p['dwd0']*.82,5),dwd1=round(p['dwd1']*.82,5)),
        dict(dwd0=round(p['dwd0']*1.16,5),dwd1=round(p['dwd1']*1.16,5)),
        dict(peak=limit(p['peak']*.90,.75,1.30)),
        dict(peak=limit(p['peak']*1.11,.75,1.30)),
        dict(trend=.90),dict(trend=1.12),dict(wdtrend=1.2),dict(wdtrend=.8)]
    # Mix the best single-axis settings for stable LR, stable WD and decay shape.
    options=options[index%len(options):]+options[:index%len(options)]
    if index%3==0:
        keys=[('slr',),('swd',),('power','floor','peak','second','cosine'),('dwd0','dwd1'),('trend','wdtrend')]
        other=p.copy()
        for tup in rng.sample(keys, rng.randint(2,4)):
            donors=[r['params'] for r in ordered[:15] if any(r['params'][k]!=p[k] for k in tup)]
            if donors:
                d=rng.choice(donors[:2])
                for k in tup:other[k]=d[k]
        options.insert(0,other)
    if index%4==3:
        options.insert(0,dict(floor=rng.choice([.05,.15,.22,.30]),power=rng.choice([.48,.68,.85,1.15]),
                              swd=round(rng.uniform(.60,1.1),4),slr=round(rng.uniform(.8,1.2),4)))
    weak=dict(dwd0=.49,dwd1=.70)
    extra=[
        dict(dwd0=.28,dwd1=.40),dict(dwd0=.385,dwd1=.55),
        dict(weak,swd=.96),dict(weak,slr=.97),dict(weak,floor=.14),
        dict(dwd0=.18,dwd1=1.0),dict(dwd0=.60,dwd1=.24),
        dict(weak,second=.87)]
    if index<len(extra):
        return BASE|extra[index],'b07'
    seen=[read(f)['params'] for f in OUT.glob('*/trial.json')]
    for mods in options:
        q=p|mods
        if q in seen:continue
        if all(.001<=lr<=1.85 and .001<=wd<=2.5 for lr,wd in
               (rates(q,n,f) for n in (0,1,2,3,60,61,62,63) for f in (0,1))):
            return q,best['id']
    return dict(p,slr=round(rng.uniform(.80,1.15),6)),best['id']
