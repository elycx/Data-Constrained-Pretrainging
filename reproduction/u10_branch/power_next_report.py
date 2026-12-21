"""Paired comparison of the predeclared power grid with linear schedules."""
import csv, os, sys, subprocess
from pathlib import Path
from power_next import OUT, ROOT, GRID, key, config, role, schedule, read, atomic_json, audit, linear
from frequency_report import write
def status():
    jobs=read(OUT/'jobs.json')
    txt=subprocess.check_output(['sacct','-X','-nP','-j',','.join(jobs),
       '--format=JobID,State%30,ElapsedRaw,AllocTRES%120,ExitCode,Start,End,NodeList'],text=True)
    states={}
    for line in txt.splitlines():
        j,state,dur,res,code,a,b,node=line.split('|')
        if j in jobs:states[j]=dict(key=jobs[j]['key'],state=state.split()[0],seconds=int(dur),resources=res,code=code,start=a,end=b,node=node)
    assert jobs.keys()==states.keys()
    (OUT/'accounting.txt').write_text('JobID|State|ElapsedRaw|AllocTRES|ExitCode|Start|End|NodeList\n'+txt)
    atomic_json(OUT/'states.json',states)
    print({j:r['state'] for j,r in states.items()})
    return states

def report():
    assert os.environ.get('SLURM_JOB_ID')
    import numpy as np
    from audit import interval
    controls={f'linear{y}':linear.OUT/f'y{y}_d9_l140_w60_s0' for y in (2,3)}
    controls['middle']=OUT.parent/'u10_periodic_starts/middle_stable/stable'
    controls['previous']=OUT/'y2_A9_q5'
    baselines={name:np.asarray(read(p/'rows.json')) for name,p in controls.items()}
    vals={name:read(p/'result.json')['validation_nll'] for name,p in controls.items()}
    assert all(abs(baselines[k].mean()-v)<1e-9 for k,v in vals.items())
    scores=[];details=[];pairs=[]
    for v in GRID:
        k=key(*v);p=OUT/k;c=config(k)
        if not (p/'result.json').exists():continue
        r=audit(c)
        snaps=read(p/'complete.json')['snapshots']
        rows=np.asarray(read(p/'rows.json'))
        w=np.array(r['weights'])
        assert len(snaps)==len(w)==226 and rows.shape==(4882,)
        a=b=0;isolated=[];heads=[];decay=[]
        for i,(s,wi,step) in enumerate(zip(snaps,w,schedule(*v),strict=True)):
            _,t,x,f,target,actual=step
            assert t==s['role']
            d=t=='decay'
            if d:decay.append(i)
            if d and i<225 and snaps[i-1]['role']!='decay':
                (heads if snaps[i+1]['role']=='decay' else isolated).append(i)
            details.append(dict(key=k,anchor=i+1,role=t,x=x,f=f,a=a,b=b,weight=wi,
                        calibration=s['calib']['nll'],validation=s['val']['nll']))
            a+=int(d);b+=int(t=='stable')
            assert a==actual
        assert len(decay)==c['decays'] and a+b==216
        val=r['validation_nll'];y,A,q=[n/10 for n in v]
        control='linear'+str(v[0])
        scores.append(dict(key=k,job=r['job'],y=y,A=A,q=q,decays=a,total=len(w),active=int((w>1e-10).sum()),
            calibration=r['calibration_nll'],validation=val,vs_linear=val-vals[control],vs_linear2=val-vals['linear2'],
            vs_middle=val-vals['middle'],vs_previous=val-vals['previous'],decay_mass=float(w[decay].sum()),isolated=len(isolated),
            isolated_mass=float(w[isolated].sum()),paired=len(heads),
            second_lower=sum(snaps[i+1]['val']['nll']<snaps[i]['val']['nll'] for i in heads),
            second_heavier=int(sum(w[i+1]>w[i] for i in heads)),gap=r['gap'],flops=c['flops']))
        for label in dict.fromkeys([control,'linear2','middle','previous']):
            diff=rows-baselines[label];lo,hi=interval(diff,32)
            pairs.append(dict(key=k,reference=label,delta=float(diff.mean()),low=lo,high=hi))
    scores.sort(key=lambda r:r['calibration'])
    assert len(scores)==8 and len(details)==1808
    write(OUT/'scores.csv',scores);write(OUT/'snapshots.csv',details);write(OUT/'paired.csv',pairs)
    lines=['# 幂函数 decay 频率对照','',
        'U = 10M，C ≈ 10¹⁸ FLOPs。D9，64,806,912 个非 embedding 参数，LR 1.40×，WD 0.60×，seed 0。第 11 至 226 轮取 x = (i−11)/215。目标频率为 A·max(0,(x−y)/(1−y))^q。若计入当前轮的频率累计和大于此前的 decay 次数，则当前轮做 decay。','',
        '全部配置共享前 54 轮。y=0.3 另外共享第 55–75 轮。y=0.2、A=0.9、q=0.5 复用已核验的作业 161134。每条轨迹按全部 226 个快照拟合非负且和为 1 的概率混合权重，用校准集 NLL 排序。相同 y 的线性参照使用 A=1、q=1，独立训练。','',
        '| y | A | q | decay | 有效数 | 校准 NLL | 验证 NLL | 对同 y 线性 | 对中段 stable |','|---|---|---|---|---|---|---|---|---|']
    for r in scores:lines.append('| {y:.1f} | {A:.1f} | {q:.1f} | {decays} | {active} | {calibration:.6f} | {validation:.6f} | {vs_linear:+.6f} | {vs_middle:+.6f} |'.format(**r))
    lines+=['','[完整数据](scores.csv) · [逐轮权重](snapshots.csv) · [配对区间](paired.csv) · [作业](jobs.txt)',
            '','差值为本组减参照，越低越好。95% 区间按验证文本每 32 行分块自助抽样 10,000 次，不反映训练种子波动。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    atomic_json(OUT/'summary.json',dict(scores=scores,reference=vals,paired=pairs))
    print('VERIFIED',len(scores),'of 8',scores[:1])
if __name__=='__main__':
    if sys.argv[1]=='state':status()
    else:report()
