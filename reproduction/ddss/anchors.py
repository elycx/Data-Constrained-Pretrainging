"""Matched interim controls. Read completed snapshots without changing any training data."""
import numpy as np
from spec import OUT, read, save
from cim_fine.cim_select import Fits
from cycle30_search.curve_scores import load_array

def score(name, lengths=(28,60)):
    path=OUT/name/'cycle'
    record=read(path/'complete_full.json')
    result={}
    for n in lengths:
        snaps=[s for s in record['snapshots'] if s['trained_epochs']<=n]
        assert len(snaps)==(n if name=='linear' else n//2)
        fits=Fits(np.stack([load_array(path,s,'calib') for s in snaps]),
                  [s['calib']['sha256'] for s in snaps],OUT/'anchor_fits'/name)
        assert fits.backend=='cpu'
        fit=fits.fit(list(range(len(snaps))))
        del fits
        probs=np.zeros(snaps[0]['val']['tokens'],np.float64)
        for s,w in zip(snaps,fit['weights'],strict=True):
            probs+=w*np.exp(load_array(path,s,'val'),dtype=np.float64)
        val=float(-np.log(probs).mean())
        print(name,n,fit['loss'],val,flush=True)
        result[n]=dict(k=len(snaps),calibration_nll=fit['loss'],validation_nll=val,weights=fit['weights'])
    return result
if __name__=='__main__':
    path=OUT/'anchors.json'
    data=read(path) if path.exists() else {name:{} for name in ('original','linear')}
    for name in ('original','linear'):
        missing=[n for n in (28,60,96) if str(n) not in data[name]]
        data[name].update(score(name,missing))
    save(path,data)
