"""Single decay endpoint, D9, LR 1.4x, WD 0.6x. Standard library only."""
import json
from pathlib import Path
COEF=json.loads(Path(__file__).with_name('model.json').read_text())

def predict(a,b,history=None,compact=False):
    """Counts cover completed post-warmup epochs strictly before the current decay."""
    if any(type(n)!=int or n<0 for n in (a,b)) or a+b>=216:
        raise ValueError('Expect nonnegative integer counts before epochs 11 through 226')
    u=a/100.
    t=(a+b+11)/100.
    x={'1':1.,'1/t':1/t,'t':t,'t^2':t*t,'u':u,'u/t':u/t,'u*t':u*t,'u^2':u*u}
    kind='counts'
    if history is not None:
        if compact or len(history)!=a+b or history.count('D')!=a or history.count('S')!=b:
            raise ValueError('D/S history must agree with counts and requires the extended model')
        x.update(prevD=int(history.endswith('D')),D5=history[-5:].count('D')/5,D20=history[-20:].count('D')/20)
        kind='recent'
    elif compact:
        kind='compact'
    return sum(x[k]*v for k,v in COEF['decay_'+kind].items())

def predict_b(b):
    """Stable count alone, matched four-term basis."""
    z=(b+11)/100
    c=COEF['decay_b_only']
    return c['1']+c['1/t']/z+c['t']*z+c['t^2']*z*z

def predict_total(a,b):
    """Elapsed epochs alone, matched four-term basis."""
    t=(a+b+11)/100
    c=COEF['decay_time']
    return c['1']+c['1/t']/t+c['t']*t+c['t^2']*t*t
