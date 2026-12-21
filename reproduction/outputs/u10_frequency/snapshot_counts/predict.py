"""Use the frozen single-snapshot regressions; only Python 3 is needed."""
import json
from pathlib import Path

COEFFICIENTS=json.loads(Path(__file__).with_name('model.json').read_text())

def predict(a,b,role=None,history=None,compact=False):
    """a, b exclude warmup and current epoch. history uses D and S, oldest first."""
    if any(type(n)!=int or n<0 for n in (a,b)) or a+b>=216:
        raise ValueError('Expect nonnegative integer counts before epochs 11 through 226')
    if role not in (None,'stable','decay'):
        raise ValueError('role must be stable, decay or None')
    u=a/100.
    t=(a+b+11)/100.
    x={'1':1.,'1/t':1/t,'t':t,'t^2':t*t,'u':u,'u/t':u/t,'u*t':u*t,'u^2':u*u}
    kind='counts'
    if history is not None:
        if role is None or compact or len(history)!=a+b or history.count('D')!=a or history.count('S')!=b:
            raise ValueError('Full D/S history, counts and current role must agree')
        x.update(prevD=int(history.endswith('D')),D5=history[-5:].count('D')/5,D20=history[-20:].count('D')/20)
        kind='recent'
    elif compact:
        if role is None:raise ValueError('Compact approximation requires a current role')
        kind='compact'
    w=COEFFICIENTS[(role or 'all')+'_'+kind]
    return sum(x[k]*v for k,v in w.items())
