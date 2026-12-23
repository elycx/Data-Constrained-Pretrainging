"""Check the published per-row losses, weights and schedules without any GPU or token data."""
from pathlib import Path
import csv,json,math,statistics
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def verify(root):
    result=read(root/'result.json')
    cfg=read(root/'config.json')
    assert result['config']==cfg
    scores=read(root/'comparison.json')
    eps=table(root/'epochs.csv')
    tr=table(root/'steps.csv')
    assert len(eps)==225 and len(tr)==4752 and cfg['flops']==999998789114658816
    assert cfg['rows']==1104768 and cfg['zero_step']==2477
    last=cfg.get('zero_last_step',2477)
    assert [int(r['update']) for r in tr if float(r['muon'])==0]==list(range(2477,last+1))
    if cfg.get('q2')==0:
        assert cfg['A2']==.5 and eps[117]['update']=='2505'
        assert [r['role'] for r in eps[117:]]==['stable','decay']*54
        assert all(abs(float(r['muon'])-.97)<1e-7 for r in tr[last:])
        assert tr[:2476]==table(ROOT/'steps.csv')[:2476]
        for a,b in zip(eps[:117],table(ROOT/'epochs.csv')[:117]):
            assert a['cal']==b['cal'] and a['val']==b['val']
    off=0
    for seg in cfg['segments']:
        for idx,start in enumerate(range(seg['begin'],seg['end'],240)):
            step=tr[off];off+=1
            assert int(step['update'])==off and int(step['part'])==1+seg['seed']
            assert abs(float(step['muon'])-(0 if 2477<=off<=last else seg['mu']))<1e-7
            if seg['role']=='decay':
                t=(min(start+240,seg['end'])-seg['begin']-240)/(seg['end']-seg['begin']-240)
                lr,wd=1-.92*t,.70+.30*t
            else:
                lr=min(off/200,1.)
                wd=.85*lr
            assert abs(float(step['lr_fraction'])-lr)<1e-10 and abs(float(step['wd_fraction'])-wd)<1e-10
        assert off==seg['steps']
        if seg['anchor']:
            row=eps[seg['anchor']-1]
            assert int(row['update'])==off and row['role']==seg['role']
    assert off==4752
    w=[float(r['weight']) for r in eps]
    assert w==result['weights'] and abs(sum(w)-1)<1e-9 and min(w)>=0 and result['gap']<=1e-7
    assert [r['role']+'-'+r['epoch'] for r in eps]==result['ids']
    rows=read(root/'rows.json')
    assert len(rows)==4882 and all(map(math.isfinite,rows))
    val=statistics.mean(rows)
    assert abs(val-result['validation_nll'])<1e-10 and abs(val-scores['metrics']['val'])<1e-10
    weighted=sum(v*float(r['val']) for r,v in zip(eps,w))
    assert abs(weighted-scores['metrics']['weighted_single'])<1e-10
    assert abs(1/sum(v*v for v in w)-scores['metrics']['ess'])<1e-8
    print(root.name,'calibration',result['calibration_nll'],'validation',val,'weighted single',weighted,'gain',weighted-val)
    for name,ref in scores['paired'].items():
        other=read(root.parent/name/'rows.json')
        assert len(rows)==len(other) and abs(val-statistics.mean(other)-ref['delta'])<1e-10
        print('  delta vs',name,ref['delta'])
if __name__=='__main__':
    verify(ROOT)
    for name in ['serial97_alt50','serial97_alt50_epoch']:
        alt=ROOT.parent/name
        if (alt/'comparison.json').exists():verify(alt)
    if (ROOT.parent/'serial97_alt50_epoch/comparison.json').exists():
        a,b=[table(ROOT.parent/k/'steps.csv') for k in ('serial97_alt50','serial97_alt50_epoch')]
        assert [i+1 for i,(u,v) in enumerate(zip(a,b)) if u!=v]==list(range(2478,2506))
        assert all(({k:v for k,v in u.items() if k!='muon'}=={k:v for k,v in v.items() if k!='muon'}) for u,v in zip(a,b))
