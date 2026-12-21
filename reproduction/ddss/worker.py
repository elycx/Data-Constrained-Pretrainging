"""One resumable DDSS trajectory or a matched one-decay-per-epoch control."""
import gc, hashlib, math, os, signal, sys, tempfile
from pathlib import Path
import numpy as np
from spec import OUT,E,read,save,sha,rates
from cycle_grid import runtime as rt
from cycle_grid.plan import rates as original_rates
from cycle_grid.score import score as finite_score
sys.path.append(str(Path(__file__).resolve().parents[1]/"cycle30_search"))
from cycle30_search.macro_worker import score as unlimited
from cim_common import targets_at

def run(name,stage):
    plan=read(OUT/'plan.json')
    rt.check_sources(plan)
    torch=rt.torch
    assert torch.__version__==plan['torch']
    path=OUT/name
    cfg=read(path/'trial.json')
    assert cfg["plan"]==sha(OUT/'plan.json') and cfg['id']==name
    ident=dict(plan=cfg['plan'],trial=sha(path/'trial.json'),name=name)
    s=plan['spec']
    start=s['prefix_rows']
    target=plan['rows'] if stage=='full' else start+int(stage)*E
    folder=path/'cycle'
    folder.mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM,rt.request_stop)
    print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.is_bf16_supported(),sys.executable,ident,stage)
    if (path/f'result_{stage}.json').exists():return
    bundle=rt.build(s,s['batch'])
    model,opt,compiled,loader=bundle
    ptr=rt.restart_pointer(folder)
    if ptr:
        state=rt.saved_state(folder)
        assert state['identity']==ident
        row=ptr['row']
    else:
        with open(plan['prefix']['path'],'rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==plan['prefix']['sha256']
        state=torch.load(plan['prefix']['path'],map_location='cpu',weights_only=False,mmap=True)
        assert state['identity']==plan['prefix']['identity'] and state['completed']==s['prefix_updates']
        row=start
    update=state['completed']
    snaps=state['snapshots']
    rt.restore(state,model,opt)
    del state
    assert row<=target
    rt.trim_pack(folder,snaps)
    print("RESUME",row,update,len(snaps),'TARGET',target)
    with tempfile.TemporaryDirectory(dir=os.getenv('SLURM_TMPDIR')) as temp:
        while row<target:
            n,offset=divmod(row-start,E)
            end=min(row+240,row+E-offset,target)
            f=(end-start-n*E)/E
            lr,wd=original_rates(s,update+1,end,105) if name=='linear' else rates(cfg['params'],n,f)
            loss=rt.train_step(*bundle,s['batch'],row,end,lr,wd)
            row=end
            update+=1
            if f==1 and (name=='linear' or n%4<2):
                snap=dict(row=row,epoch=targets_at(row)/s['U'],cycle=len(snaps)+1,update=update,role='end',
                          trained_epochs=n+1,train_nll=loss)
                snap.update({split:rt.evaluation(compiled,s['batch'],folder,Path(temp),split) for split in rt.SPLITS})
                snaps.append(snap)
                print('SNAPSHOT',n+1,len(snaps),snap['val']['nll'])
            if f==1 or row==target:
                save(folder/'progress.json',dict(row=row,epochs=(row-start)/E,update=update,flops=row*s['row_flops'],snapshots=len(snaps)))
            if rt.STOP or row==target or (f==1 and (n+1)%8==0):
                rt.save_state(folder,model,opt,ident,update,row,snaps)
                if rt.STOP: raise SystemExit(75)
    del bundle,model,opt,compiled,loader
    gc.collect()
    torch.cuda.empty_cache()
    cost=(row-start)//E
    assert [q['trained_epochs'] for q in snaps]==[n+1 for n in range(cost) if name=='linear' or n%4<2]
    record=dict(identity=ident,updates=update,rows=row,snapshots=snaps)
    save(folder/f'complete_{stage}.json',record)
    result=unlimited(snaps,folder,'all_'+stage,cost,ident)
    if stage=='full':
        assert update==6085 and len(snaps)==(113 if name=='linear' else 57)
        save(folder/'complete.json',record)
        group=dict(plan['group'],name=name,budgets=[dict(plan['group']['budgets'][0],cycles=len(snaps))])
        finite_score(group,round(cfg['params']['peak']*100),folder,record,plan,rt.read_snapshot,lambda:rt.STOP)
    save(path/f'result_{stage}.json',dict(**cfg,stage=stage,flops=row*s['row_flops'],rows=row,
         job=os.environ['SLURM_JOB_ID'],unlimited=result))
    print('FINISHED',name,stage,result['calibration_nll'],result['validation_nll'])
if __name__=='__main__':
    run(*sys.argv[1:])
