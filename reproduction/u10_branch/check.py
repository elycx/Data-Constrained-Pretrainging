"""Lightweight checks, without importing the GPU trainer."""
import random
from pathlib import Path
import numpy as np
import decay

class Scalar:
    def __init__(self, value):
        self.value = value
    def mul_(self, factor):
        self.value *= factor


def check():
    assert (decay.E,decay.PAD)==(4883,384)
    tokens=np.memmap(Path(__file__).resolve().parents[1]/'outputs/data/train.bin',dtype=np.uint16,mode='r')
    assert len(tokens)==decay.U
    rng = random.getstate()
    seeds=set()
    for i in range(decay.FIRST,decay.LAST+1):
        seed,shift,rows=decay.layout(i)
        assert (seed,shift,rows)==decay.layout(i)
        seeds.update([seed,seed+1])
        assert len(rows)==decay.E and 1<=shift<=decay.PAD
        ordered=sorted(rows)
        assert ordered!=rows and ordered[0][0]==0 and ordered[-1][1]==decay.U
        assert all(b==c for (_,b),(c,_) in zip(ordered,ordered[1:]))
        assert all(0<b-a<=decay.L for a,b in rows)
        sample=[ordered[0],rows[20],ordered[-1]]
        x,y=decay.arrays(tokens,sample)
        for j,(a,b) in enumerate(sample):
            n=b-a
            assert np.array_equal(y[j,:n],tokens[a:b]) and np.all(y[j,n:]==-100)
            assert x[j,0]==(tokens[a-1] if a else 50256)
            assert np.array_equal(x[j,1:n],tokens[a:b-1])
    assert len(seeds)==116 and random.getstate()==rng
    states=[dict(momentum_buffer=Scalar(4),second_momentum_buffer=Scalar(7)),
            dict(exp_avg=Scalar(-6),exp_avg_sq=Scalar(11),step=123)]
    assert decay.halve_first_moments(states)=={'muon':1,'adamw':1}
    assert [v.value if isinstance(v,Scalar) else v for s in states for v in s.values()]==[2,7,-3,11,123]
    for i in range(0,decay.E,240):
        f=(min(i+240,decay.E)-240)/(decay.E-240)
        assert decay.rates(i)==(.9*(1-.92*f),.8*(.7+.3*f))
    print('58 disjoint seed pairs, exact 10M target coverage, 4883 rows, 21 LR/WD updates, first moments only: OK')


if __name__=='__main__':
    check()
