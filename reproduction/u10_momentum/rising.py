"""Small follow-up grid centered on the calibration winner of the endpoint sweep."""
from tune import SEARCH,ROOT,read,config,atomic_json
def plan():
    scores={k:read(ROOT/k/'selection.json')['calibration_nll'] for k in ('b60','b70','b80','b90','b94','b95','b96','b97','b98','b99')}
    assert min(scores,key=scores.get)=='b99'
    # All trials differ in one input relative to b99. Depth recomputes the transfer recipe.
    trials=[[9,140,61,85,40,99.5], [9,134,61,85,40,99],
            [9,140,61,100,40,99], [9,140,64,85,40,99],
            [9,140,61,85,32,99], [10,140,61,85,40,99],
            [9,140,61,85,48,99]]
    for i,p in enumerate(trials,1):
        assert sum(a!=b for a,b in zip(p,[9,140,61,85,40,99]))==1
        c=config(p)
        assert c['shared']==(97 if i in [1,3,7] else 0)
        f=SEARCH/f'trial{i:02d}'/'config.json'
        if f.exists():assert read(f)==c
        else:atomic_json(f,c)
        print(i,p,c['first'],c['epochs'],c['flops'],c['shared'],c['momentum'][-1])
    atomic_json(SEARCH/'rising.json',dict(based_on=scores,params=trials,selected='b99'))
if __name__=='__main__':plan()
