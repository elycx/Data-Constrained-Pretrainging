from prefix import *
from scipy.optimize import minimize
import torch
def calc(P,n,w):
    X=P[:n]
    nt=X.shape[1]
    def fun(w):
        q=torch.as_tensor(w,device='cuda')@X
        g=-(X@q.reciprocal())/nt
        return -q.log_().mean().item(),g.cpu().numpy()
    def check(w):
        val,g=fun(w)
        return val,max(0.,float(-g.min()-1)),g
    val,gap,g=check(w)
    if gap<=1e-7:return w,gap,val,0
    opt=minimize(fun,w,method='SLSQP',jac=True,bounds=[(0,1)]*n,constraints=[dict(type='eq',fun=lambda x:x.sum()-1,jac=lambda x:np.ones_like(x))],options=dict(ftol=1e-12,maxiter=500))
    w=np.maximum(opt.x,0)
    w/=w.sum()
    for it in range(40):
        val,gap,g=check(w)
        if gap<=1e-7:
            assert w.min()>=0 and abs(w.sum()-1)<1e-10
            return w,gap,val,it+opt.nit
        ids=np.flatnonzero((w>1e-12)|(g<g@w-1e-9))
        q=torch.as_tensor(w,device='cuda')@X
        h=torch.zeros((len(ids),len(ids)),device='cuda',dtype=torch.float64)
        ii=torch.as_tensor(ids,device='cuda')
        for j in range(0,nt,131072):
            rat=X[:,j:j+131072].index_select(0,ii)
            rat.div_(q[j:j+131072]);h.addmm_(rat,rat.T)
        ones=np.ones((len(ids),1))
        mat=np.block([[h.cpu().numpy()/nt,ones],[ones.T,np.zeros((1,1))]])
        direction=np.zeros_like(w)
        direction[ids]=np.linalg.lstsq(mat,np.r_[-g[ids],0.],rcond=1e-13)[0][:-1]
        neg=direction<0
        alpha=min(1.,np.min(-w[neg]/direction[neg])) if np.any(neg) else 1.
        for i in range(32):
            y=np.maximum(0.,w+alpha*direction)
            y/=y.sum()
            if fun(y)[0]<=val+1e-14:break
            alpha*=.5
        w=y
    raise RuntimeError((n,gap))
def work():
    from cycle_grid import runtime as rt
    assert os.environ['SLURM_JOB_ID'] and torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.11)
    print('GPU',torch.cuda.get_device_name(),torch.cuda.mem_get_info())
    assert torch.cuda.mem_get_info()[0]>18*1024**3
    start=time.time()
    P=torch.empty((226,2097152),dtype=torch.float64,device='cuda')
    V=torch.empty((226,9998336),dtype=torch.float64)
    root=dest/'verified'
    root.mkdir(exist_ok=True)
    results=[]
    def get(i,split,a):
        val=rt.read_snapshot(homes[i+1],split,snaps[i])
        assert abs(-val.mean(dtype=np.float64)-snaps[i][split]['nll'])<1e-8
        a[i].copy_(torch.from_numpy(val)).exp_()
    for k,r,snaps,homes in sorted(runs(),key=lambda item: ['keep','twice','once11','once177','once162'].index(item[0])):
        start_i=0 if k=='keep' else 161
        for i in range(start_i,226):get(i,'calib',P)
        print('READ',k,time.time()-start)
        w=np.ones(161)/161 if k=='keep' else fixed.copy()
        if k=='keep':
            w,gap,cal,it=calc(P,161,w)
            fixed=w.copy()
            base=dict(epoch=161,cal=cal,gap=gap,ess=float(1/(w@w)),latest=float(w[-1]),weights=w.tolist())
            print('BASE',it,cal,gap,time.time()-start)
        rows=[dict(base)]
        for n in range(162,227):
            w,gap,cal,it=calc(P,n,np.r_[w,0.])
            rows.append(dict(epoch=n,cal=cal,gap=gap,ess=float(1/(w@w)),latest=float(w[-1]),weights=w.tolist()))
            if n%10==0 or n==226:print('FIT',k,n,it,cal,time.time()-start)
        assert abs(cal-r['calibration_nll'])<1e-7
        atomic_json(root/(k+'-weights.json'),rows)
        for i in range(start_i,226):
            get(i,'val',V)
            if i%50==0:print('VAL',k,i,time.time()-start)
        W=torch.tensor([row['weights']+[0.]*(226-row['epoch']) for row in rows],dtype=torch.float64,device='cuda')
        values=torch.zeros(len(rows),dtype=torch.float64,device='cuda')
        for chunk in V.split(262144,dim=1):values-=(W@chunk.cuda()).log_().sum(1)
        values/=V.shape[1]
        for row,v in zip(rows,values.tolist()):
            row.pop('weights')
            row['val']=v
        print('CHECK',k,rows[-1]['val'],rows[-1]['val']-r['validation_nll'],time.time()-start,torch.cuda.max_memory_reserved())
        assert abs(rows[-1]['val']-r['validation_nll'])<1e-6
        atomic_json(root/(k+'.json'),rows)
        results.extend(dict(run=k,**row) for row in rows)
    with (root/'ensemble.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=results[0].keys());wr.writeheader();wr.writerows(results)
    print('VERIFIED',len(results))
if __name__=='__main__':work()
