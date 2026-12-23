"""One held-out training seed, independent ensembles. Rebuild the prefix once."""
import sys
from unittest.mock import patch
from pathlib import Path
import train as t

DEST=t.ROOT/'seed1'
original=t.plan
def plan(name):
    c=original(name)
    return dict(c,seed=1,replicate_code=t.digest(__file__))

def main(name):
    t.MIN.update({f'b{i}':i/100 for i in [94,95,96,97,98,99]})
    with patch.object(t,'PRE',DEST/'prefix97'),patch.object(t,'ROOT',DEST),patch.object(t,'plan',plan):
        t.main(name)
if __name__=='__main__':main(sys.argv[1])
