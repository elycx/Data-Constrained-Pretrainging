"""D9: use the epoch immediately before this one to set the Muon coefficient."""
import sys
from unittest.mock import patch
from collections import Counter
import train as t
from train import ROOT, PRE, read, atomic_json, digest

NAME='prev_stage'
D=ROOT/NAME
def schedule():
    prefix=t.plan('prefix97')
    assert prefix==read(PRE/'config.json')
    assert read(PRE/'work/restart.json')['update']==97
    c=read(ROOT/'b95/config.json')
    assert c['shared']==97 and c['seed']==0 and c['epochs']==226 and c['stages']==prefix['stages']
    assert c['momentum']==[.95]*226 and c['code']==digest(t.__file__)
    assert c['stages'][96:99]==['stable','decay','stable']
    mus=[.95]*97+[{'stable':.97,'decay':.95}[stage] for stage in c['stages'][96:225]]
    assert len(mus)==226 and mus[96:100]==[.95,.97,.95,.97]
    assert mus[97:].count(.97)==74 and mus[97:].count(.95)==55
    return prefix,dict(c,momentum=mus,policy='previous_epoch',after_stable=.97,after_decay=.95,policy_code=digest(__file__))

def main():
    prefix,c=schedule()
    print('AFTER EPOCH 97',Counter(c['momentum'][97:]))
    print([(i,c['stages'][i-2],c['stages'][i-1],c['momentum'][i-1]) for i in [98,99,100,225,226]])
    if sys.argv[1]=='plan':return
    def plan(name):
        return {'prefix97':prefix,NAME:c}[name]
    def coefficient(i,m):
        return .95 if i<=97 else c['momentum'][i-1]
    with patch.object(t,'plan',plan),patch.object(t,'beta',coefficient):
        t.main(NAME)
    s=read(D/'complete.json')['snapshots']
    assert s[:97]==read(PRE/'complete.json')['snapshots']
    assert all(r['updates']==6+21*r['anchor'] for r in s)
    for prev,cur in zip(s[96:-1],s[97:],strict=True):
        assert cur['momentum']==(.97 if prev['role']=='stable' else .95)
    print('AUDITED previous stage, 226 snapshots, 4752 updates')
if __name__=='__main__':main()
