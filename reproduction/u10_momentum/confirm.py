"""Repeat the configuration chosen on seed zero, always fit a separate single-trajectory ensemble."""
import sys
from unittest.mock import patch
import tune
import train
import replicate
from train import ROOT,read,atomic_json,digest
orig=tune.config
def config(params):
    with patch.object(train,"plan",replicate.original):
        return dict(orig(params),seed=1,confirmation_code=digest(__file__))

def main():
    if sys.argv[1]=='check':
        for p in read(tune.SEARCH/'rising.json')['params']:
            c=config(p)
            print(c['params'],c['seed'],c['shared'],c['end'])
        return
    winner=read(ROOT/'verified.json')['selected_seed0']
    assert winner.startswith('search/trial')
    d=ROOT/winner
    name=d.name
    c0=read(d/'config.json')
    c=config(c0['params'])
    assert all(c[k]==v for k,v in c0.items() if k!='seed')
    f=replicate.DEST/name/'config.json'
    if f.exists():assert read(f)==c
    else:atomic_json(f,c)
    if sys.argv[1]=='plan':print('Confirm',winner,c['params'],c['seed'],c['shared']);return
    with patch.object(tune,'SEARCH',replicate.DEST),patch.object(tune,'PRE',replicate.DEST/'prefix97'),patch.object(tune,'config',config),patch.object(train,'plan',replicate.plan):
        tune.run(name)
if __name__=='__main__':main()
