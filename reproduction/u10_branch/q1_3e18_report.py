"""Lightweight scheduling checks on login, paired block bootstrap in a CPU allocation."""
import csv, itertools, math
import q1_3e18 as train
from q1_3e18 import read,atomic_json,OUT,CASES,q,patch,config,subprocess,datetime,os,sys,Path,rec
def write(name,rows):
    temp=OUT/(name+'.tmp')
    with temp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    temp.replace(OUT/name)

def collect():
    jobs=read(OUT/'jobs.json')
    if not os.environ.get('SLURM_JOB_ID'):
        txt=subprocess.check_output(['sacct','-X','-nP','-j',','.join(jobs),
           '--format=JobID,State%30,ElapsedRaw,AllocTRES%120,ExitCode,Start,End,NodeList'],text=True)
        (OUT/'accounting.txt').write_text('JobID|State|ElapsedRaw|AllocTRES|ExitCode|Start|End|NodeList\n'+txt)
        states={}
        for line in txt.splitlines():
            jid,state,elapsed,res,code,start,end,node=line.split('|')
            if jid in jobs:states[jid]=dict(key=jobs[jid]['key'],state=state.split()[0],seconds=int(elapsed),resources=res,code=code,start=start,end=end,node=node)
        assert states.keys()==jobs.keys()
        atomic_json(OUT/'states.json',states)
    states=read(OUT/'states.json')
    latest={j['key']:jid for jid,j in jobs.items()}
    print(datetime.datetime.now().isoformat(timespec='seconds'),'GPU hours',sum(st['seconds'] for st in states.values() if 'gres/gpu=1' in st['resources'])/3600)
    scores=[];rows=[]
    for k,jid in latest.items():
        c=config(k)
        assert c==read(OUT/k/'config.json')
        f=Path(jobs[jid]['log']);log=f.read_text() if f.is_file() else ''
        ep=[s.split() for s in log.split('starting the command as a Slurm step.')[-1].splitlines() if s.startswith('EPOCH ')]
        for e in ep:
            assert e[3]==c['stages'][int(e[1])-1] and int(e[2])==c['epochs']
        state=states[jid]['state']
        if (OUT/k/'result.json').exists():
            with patch.object(q,'OUT',OUT):r=q.audit(c)
            assert r['job']==jid
            if state=='COMPLETED':
                assert states[jid]['code']=='0:0' and 'succeeded' in log and 'VERIFIED '+k in log
            print(jid,k,state,r['calibration_nll'],r['validation_nll'])
            scores.append(dict(key=k,job=jid,**{n:c[n] for n in ['U','C','N','depth','flops','transfer_epochs','q','A','y']},
                **rec.optimizer_rates(c['peak_lr'],c['peak_wd']),first=c['first'],decays=c['decays'],epochs=c['epochs'],
                active=sum(r['active'].values()),mass=r['mass']['decay'],cal=r['calibration_nll'],val=r['validation_nll'],gap=r['gap']))
            for s,w in zip(read(OUT/k/'complete.json')['snapshots'],r['weights'],strict=True):
                i=s['anchor'];x=(i-c['warm']-1)/(c['epochs']-c['warm']-1) if i>c['warm'] else None
                rows.append(dict(key=k,anchor=i,role=s['role'],x=x,frequency=c['A']*max(0,(x-c['y'])/(1-c['y'])) if x is not None else 0,
                    weight=w,cal=s['calib']['nll'],val=s['val']['nll'],train_job=s['job']))
        else:
            eta=''
            if len(ep)>2:
                speed=(int(ep[-1][-1])-int(ep[0][-1]))/(len(ep)-1)
                eta=datetime.datetime.fromtimestamp(int(ep[-1][-1])+speed*(c['epochs']-int(ep[-1][1]))+80).strftime('%H:%M')
            print(jid,k,state,eta,log.splitlines()[-1][:105] if log else '')
    if scores:
        scores.sort(key=lambda r:r['cal'])
        write('scores.csv',scores);write('snapshots.csv',rows)
    return scores,rows
def finalize(scores,rows):
    assert os.environ['SLURM_JOB_ID'] and len(scores)==4 and len(rows)==685
    import numpy as np
    from audit import interval
    vals={r['key']:np.asarray(read(OUT/r['key']/'rows.json')) for r in scores}
    pairs=[]
    for k,ref in itertools.permutations(CASES,2):
        if ref!='formula' and k!=scores[0]['key']:continue
        diff=vals[k]-vals[ref];lo,hi=interval(diff,32)
        pairs.append(dict(key=k,reference=ref,delta=float(diff.mean()),low=lo,high=hi))
    write('paired.csv',pairs)
    lines=['# U = 20M，C = 3×10¹⁸ · q = 1 公式外推','',
        'seed 0。完整轨迹按轮取快照，全量拟合概率混合权重。按校准 NLL 排序，验证集仅用于报告。主矩阵 LR 是 Muon 参数组的峰值，未含按形状的修正。D12 公式和 WD 组的调度与学习率完全一致。迁移组沿用 20M / 2×10¹⁸ 获选配置的归一化参数，按本轮预算重算峰值。D13 按模型大小重新计算全部参数。此轮结果没有回填到用于预测的公式中。','',
        '| 方案 | 层数 | y | A | LR | WD | peak_lr | decay | 有效 / 总数 | 校准 NLL | 验证 NLL |',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in scores:
        lines.append('| {key} | {depth} | {y:.6f} | {A:.6f} | {matrix_lr:.7f} | {peak_wd:.6f} | {peak_lr:.7f} | {decays} | {active}/{epochs} | {cal:.6f} | {val:.6f} |'.format(**r))
    lines+=['','差值为本组减参照。区间按 32 行验证文本分块自助抽样 10,000 次，未覆盖随机种子差异。','',
        '[配置与分数](scores.csv) · [权重](snapshots.csv) · [配对差值](paired.csv) · [作业](jobs.txt) · [用量](accounting.txt)']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    atomic_json(OUT/'summary.json',dict(scores=scores,paired=pairs,report=os.environ['SLURM_JOB_ID']))
    print('VERIFIED 4 configurations, 685 snapshots',scores[0]['key'])
if __name__=='__main__':
    sc,rows=collect()
    if 'final' in sys.argv:finalize(sc,rows)
