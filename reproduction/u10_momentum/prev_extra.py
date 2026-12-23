"""D9, seed 0. The pair is (after stable, after decay), indexed by previous epoch."""
import sys
from unittest.mock import patch
import train as t
from train import ROOT, PRE, read, digest
import prev_stage as old
GRID=ROOT/'prev_grid'
PAIRS=[(98,98),(97,98)]
def schedule(index):
    prefix,ref=old.schedule()
    assert ref==read(old.D/'config.json') and ref['y']==.4 and ref['q']==1
    assert 1<=index<=len(PAIRS)
    a,b=PAIRS[index-1]
    name=f's{a}_d{b}'
    mu=dict(stable=a/100,decay=b/100)
    seq=[.95]*97+[mu[stage] for stage in ref['stages'][96:-1]]
    assert len(seq)==226 and seq[96:100]==[.95,a/100,b/100,a/100]
    assert ref['stages'][96:-1].count('stable')==74 and ref['stages'][96:-1].count('decay')==55
    assert all(seq[i]==mu[ref['stages'][i-1]] for i in range(97,226))
    c=dict(ref,momentum=seq,after_stable=a/100,after_decay=b/100,policy_code=digest(__file__))
    assert {k for k in c if c[k]!=ref[k]}<=set(['momentum','after_stable','after_decay','policy_code'])
    return name,prefix,c
def verify(name,c):
    d=GRID/name
    record=read(d/'complete.json')
    assert c==record['config']==read(d/'config.json')==read(d/'result.json')['config']
    s=record['snapshots']
    assert len(s)==226 and s[:97]==read(PRE/'complete.json')['snapshots']
    assert all(r['updates']==6+21*i and r['anchor']==i for i,r in enumerate(s,1))
    assert [r['role'] for r in s]==c['stages'] and [r['momentum'] for r in s]==c['momentum']
    for prev,cur in zip(s[96:-1],s[97:],strict=True):
        assert cur['momentum']==c['after_'+prev['role']]
    print('AUDITED',name,len(s),s[-1]['updates'])
    return s
def main(i):
    name,prefix,c=schedule(i)
    print(name,'epochs 97-100',c['momentum'][96:100],'final',c['momentum'][-1])
    if sys.argv[1]=='plan':return
    def plan(key):return {'prefix97':prefix,name:c}[key]
    with patch.object(t,'ROOT',GRID),patch.object(t,'plan',plan),patch.object(t,'beta',lambda n,_:c['momentum'][n-1] if n>97 else .95):
        t.main(name)
    verify(name,c)
if __name__=='__main__':
    if sys.argv[1]=='plan':
        for i in range(1,len(PAIRS)+1):main(i)
    else:main(int(sys.argv[1]))
