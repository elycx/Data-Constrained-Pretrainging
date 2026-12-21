"""Read only finalized prediction mixtures. Keep truncated development probes separate."""
import csv,os,sys
from collections import defaultdict
from pathlib import Path
from frequency import OUT,read,atomic_json,config,schedule,audit,role
from frequency_submit import JOBS

def write(dest,records):
    if not records:return
    temp=dest.with_suffix('.tmp')
    with temp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    temp.replace(dest)

def collect():
    jobs=read(JOBS)
    acc=read(OUT/'states.json') if (OUT/'states.json').exists() else {}
    pending={}
    data=[]
    details=[]
    tests=[]
    for path in sorted((OUT/'probes').glob('*/result.json')):
        r=read(path);c=r['config']
        snap=read(path.parent/'complete.json')['snapshots']
        assert len(snap)==c['epochs']<c['full_epochs']
        assert [s['role'] for s in snap]==[role(c,i) for i in range(1,c['epochs']+1)]
        assert abs(sum(read(path.parent/'rows.json'))/4882-r['validation_nll'])<1e-9
        tests.append(dict(y=c['y10']/10,depth=c['depth'],lr=c['lr'],wd=c['wd'],cal=r['calibration_nll'],
            val=r['validation_nll'],epochs=c['epochs'],flops=c['flops'],decays=sum(s['role']=='decay' for s in snap),job=r['job']))
    for jid,job in jobs.items():
        c=config(*job['v'])
        name=c['key']
        assert name==job['key']
        pending[name]=dict(y=c['y10']/10,depth=c['depth'],N=c['N'],lr=c['lr'],wd=c['wd'],seed=c['seed'],
                           epochs=c['epochs'],decays=c['decays'],job=jid,state=acc.get(jid,{}).get('state','UNKNOWN'))
    for name,r in pending.items():
        if not (OUT/name/'result.json').exists():continue
        c=config(*jobs[r['job']]['v'])
        res=audit(c)
        r.update(job=res['job'],state='VERIFIED')
        data.append(dict(**r,key=name,peak_lr=c['peak_lr'],peak_wd=c['peak_wd'],flops=c['flops'],
             cal=res['calibration_nll'],val=res['validation_nll'],gap=res['gap'],active=sum(res['active'].values()),
             decay_weight=res['mass']['decay'],stable_weight=res['mass']['stable'],warmup_weight=res['mass']['prefix']))
        seq=schedule(c['depth'],c['y10'])
        for s,w,step in zip(read(OUT/name/'complete.json')['snapshots'],res['weights'],seq,strict=True):
            i,t,x,f,target,count=step
            details.append(dict(key=name,anchor=i,role=t,x=x,f=f,target=target,actual=count,weight=w,
                            cal=s['calib']['nll'],val=s['val']['nll']))
    data.sort(key=lambda r:r['cal'])
    return data,list(pending.values()),details,tests

def make():
    data,pending,details,tests=collect()
    write(OUT/'scores.csv',data)
    write(OUT/'snapshots.csv',details)
    write(OUT/'probes'/'scores.csv',tests)
    write(OUT/'status.csv',pending)
    previous=OUT.parent/'u10_periodic_starts/middle_stable'
    ref=read(previous/'stable/result.json')['validation_nll']
    leaders={}
    for r in data:leaders.setdefault(r['y'],r)
    intervals=[]
    matched=[]
    if data:
        import numpy as np
        from audit import interval
        base=np.asarray(read(previous/'stable/rows.json'))
        for r in leaders.values():
            d=np.asarray(read(OUT/r['key']/'rows.json'))-base
            lo,hi=interval(d,32)
            intervals.append(dict(y=r['y'],key=r['key'],diff=d.mean(),lo=lo,hi=hi))
        write(OUT/'paired.csv',intervals)
        control='y2_d9_l140_w60_s0'
        if (OUT/control/'rows.json').exists():
            baseline=np.asarray(read(OUT/control/'rows.json'))
            for r in data:
                if r['key'] not in ('y3_d9_l140_w60_s0','y4_d9_l140_w60_s0'):continue
                d=np.asarray(read(OUT/r['key']/'rows.json'))-baseline
                lo,hi=interval(d,32)
                matched.append(dict(y=r['y'],key=r['key'],control=control,diff=d.mean(),lo=lo,hi=hi))
            write(OUT/'paired_y2.csv',matched)
    series=defaultdict(list)
    for s in details:
        series[s['key']].append([s['role'],s['weight'],s['val']])
    atomic_json(OUT/'summary.json',dict(reference=ref,results=data,leaders=list(leaders.values()),paired=intervals,matched=matched,
         status=pending,probes=tests,series=series))
    lines=['# 线性增加 decay 频率的无分叉训练','',
       'U = 10M，C = 10¹⁸ FLOPs。沿用前 200 次优化器更新的 warmup，所在轮的余下部分维持 stable。其后 M 个完整 epoch 的位置为 x = j/(M−1)，j 从 0 到 M−1。目标频率 f = max(0, (x−y)/(1−y))。比较截至当前轮的频率之和与此前实际 decay 次数，只有前者严格更大时才执行 decay。用有理数比较，累计实际次数等于目标累计和的向上取整。','',
       '保持数据、每轮快照和全量联合拟合口径一致。每个 y 按校准集 NLL 选配置，验证集 NLL 用于报告。参照为 40% 起点、中间 30 轮 stable 的 {:.6f}。'.format(ref),'',
       '## 完整预算对照','',
       '| y | N | LR × | WD × | decay / 总数 | 有效数 | 校准 NLL | 验证 NLL | 相对参照 |',
       '|---|---|---|---|---|---|---|---|---|']
    for y in sorted({r['y'] for r in pending}):
        if y in leaders:
            r=leaders[y]
            lines.append('| {y:.1f} | {N:,} | {lr:.2f} | {wd:.2f} | {decays}/{epochs} | {active} | {cal:.6f} | {val:.6f} | {delta:+.6f} |'.format(**r,delta=r['val']-ref))
        else:lines.append(f'| {y:.1f} | 暂无完整结果 | | | | | | | |')
    lines+=['',f'完成 {len(data)} / {len(pending)} 个配置。[作业状态](status.csv) · [提交记录](jobs.txt)']
    if data:
        lines+=['','[全部配置](scores.csv) · [逐快照权重](snapshots.csv) · [分块配对区间](paired.csv)',
             '','区间按验证文本每 32 行配对分块，自助抽样 10,000 次。只覆盖固定训练轨迹下的文本抽样波动。']
    if matched:
        lines+=['','[固定 D9、LR 1.40×、WD 0.60× 与 y=0.2 的配对差值](paired_y2.csv)']
    lines+=['','## 短程调试','',
        'D9 在前 55 个快照上拟合，运算量约 2.442 × 10¹⁷ FLOPs。调度使用原始完整时间轴，核对了每步 LR、WD 和数据位置。此处仅用于选择候选，不能和满预算的验证分数直接比较。','',
        '| y | D | LR × | WD × | decay | 校准 NLL | 验证 NLL |','|---|---|---|---|---|---|---|']
    for t in tests:lines.append('| {y:.1f} | {depth} | {lr:.2f} | {wd:.2f} | {decays} | {cal:.6f} | {val:.6f} |'.format(**t))
    lines+=['','[短程结果](probes/scores.csv) · [短程作业](probes/accounting.txt)']
    tmp=OUT/'README.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(OUT/'README.md')
    print('VERIFIED',len(data),len(pending),len(tests),leaders)

if __name__=='__main__':
    assert os.getenv('SLURM_JOB_ID') or sys.argv[1]=='light' and not list(OUT.glob('y*/result.json'))
    make()
