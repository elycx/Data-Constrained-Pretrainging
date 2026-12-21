"""q=1 recipe calculator. All numbers use token positions, FLOPs and non-embedding N."""
import argparse, json, math
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'outputs/q1_joint/fit'
FIELDS=('y','A','lr','wd')

def arch(d):
    n=49152*d**3+3219456*d
    gates=((d+1)//2)*32*d
    keys=[2048 if j%4==3 or j==d-1 else 1025 for j in range(d)]
    pairs=sum(k*2048-k*(k-1)//2 for k in keys)
    return n,2048*(6*(n+gates)+12*64*d*pairs//2048)

def epochs(U,C,row_flops):
    whole,lead=divmod(C//row_flops,(U+2047)//2048)
    return whole+lead*2048/U

def peaks(U,N,R,lr,wd):
    e=3.953e4*U**-1.0141*N**.2735*R**.1199
    b=107.5*U**-.8702*N**.3978*R**.6600
    return e/b*lr,b*wd

def optimizer_rates(peak_lr,peak_wd):
    return dict(matrix_lr=.08*peak_lr,peak_wd=peak_wd,peak_lr=peak_lr,embedding_lr=.3*peak_lr,
                unembedding_lr=.004*peak_lr,resid_lr=.005*peak_lr,x0_lr=.5*peak_lr)

def absolute(result):
    f=result['fit']
    result['fit']=dict(y=f['y'],A=f['A'],**optimizer_rates(f['peak_lr_multiplier'],f['peak_wd']))
    if 'tested' in result:
        r=result['tested'].copy()
        r.pop('lr');r.pop('wd')
        r.update(optimizer_rates(r['peak_lr'],r['peak_wd']))
        result['tested']=r
    return result

def recommend(U,C,N,row_flops=None,model=None):
    U,C,N=map(int,(U,C,N))
    if min(U,C,N)<=0:raise ValueError('U, C and N must be positive')
    if model is None:model=json.loads((OUT/'model.json').read_text())
    grid=[arch(d) for d in range(8,15)]
    exact=dict(grid).get(N)
    notes=[]
    if row_flops is None:
        row_flops=exact
        if not exact:
            i=next((i for i,(n,f) in enumerate(grid) if n>N),len(grid))
            i=min(max(1,i),len(grid)-1)
            (a,x),(b,z)=grid[i-1:i+1]
            w=min(1,max(0,(N-a)/(b-a)))
            row_flops=round(N*((1-w)*x/a+w*z/b))
            notes.append('Estimated FLOPs per 2048-token row from this model family. Supply --row-flops for another architecture.')
    if row_flops<=0:raise ValueError('Expected positive row FLOPs')
    R=epochs(U,C,int(row_flops))
    if R<=1:raise ValueError('Insufficient compute for the ramp')
    if not (1e7<=U<=2e7 and 5e17<=C<=2e18 and 50921472<=N<=179945472 and 73<=R<=227):
        notes.append('Extrapolation beyond the observed comparisons.')
    t=max(0.,min(1.,math.log2(R/120)))
    y,A,l,w=[a+b*t for a,b in model['coefficients']]
    rec=dict(y=y,A=A,lr=math.exp(l),wd=math.exp(w))
    def with_peaks(v):
        pl,pw=peaks(U,N,R,v['lr'],v['wd'])
        return dict(v,peak_lr_multiplier=pl,peak_wd=pw)
    match=next((x for x in model['cells'] if (x['U'],x['C'],x['N'],x['row_flops'])==(U,C,N,row_flops)),None)
    result=dict(U=U,C=C,N=N,R=R,row_flops=row_flops,q=1,fit=with_peaks(rec),notes=notes)
    if match:
        result['tested']=match
        if match['n']==1:notes.append('Only one tested configuration. No within-cell comparison.')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for item in ['U','C','N']:p.add_argument(item,type=lambda x:int(float(x)))
    p.add_argument('--row-flops',type=int)
    a=p.parse_args()
    print(json.dumps(absolute(recommend(a.U,a.C,a.N,a.row_flops)),indent=2))
