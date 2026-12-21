"""Compare calibration-selected schedules and matched controls on fixed text."""
import csv
import datetime
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from q08 import OUT, read, atomic_json, base, config, digest, SRC

def write_csv(name, items):
    if not items:
        return
    dest=OUT/name
    temp=dest.with_suffix('.tmp')
    with temp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
    temp.replace(dest)

def status():
    jobs=read(OUT/'jobs.json')
    data=subprocess.check_output(['sacct','-X','-nP','-j',','.join(jobs),
        '--format=JobID,State%30,ElapsedRaw,AllocTRES%120,ExitCode,Start,End,NodeList'],text=True)
    (OUT/'accounting.txt').write_text('JobID|State|ElapsedRaw|AllocTRES|ExitCode|Start|End|NodeList\n'+data)
    rows=[]
    for line in data.splitlines():
        jid,state,t,res,code,start,end,node=line.split('|')
        job=jobs[jid]
        path=Path(job['log'])
        log=path.read_text() if path.is_file() else ''
        epochs=[l.split() for l in log.splitlines() if l.startswith('EPOCH ')]
        eta=''
        if len(epochs)>2 and state=='RUNNING':
            dt=(int(epochs[-1][-1])-int(epochs[0][-1]))/(len(epochs)-1)
            eta=datetime.datetime.fromtimestamp(int(epochs[-1][-1])+dt*(226-int(epochs[-1][1]))+90).strftime('%H:%M')
        key=job['key']
        r=dict(job=jid,key=key,state=state,seconds=int(t),exit=code,node=node,
               epoch=int(epochs[-1][1]) if epochs else 0,eta=eta)
        if state=='COMPLETED':
            assert code=='0:0' and 'succeeded' in log and 'VERIFIED '+key in log
            assert read(OUT/key/'result.json')['job']==jid
        rows.append(r)
        print(jid,key,state,r['epoch'],eta,log.splitlines()[-1][:98] if log else '')
    write_csv('progress.csv',rows)

def report():
    import numpy as np
    from audit import interval
    assert os.environ['SLURM_JOB_ID']
    jobs=read(OUT/'jobs.json')
    scores=[]
    snapshots=[]
    text={}
    def collect(path, source):
        c=read(path/'config.json')
        if source=='old':
            r=base.history.audit(c)
            y,A,q=[i/10 for i in c['params']]
        else:
            with patch.object(base,'OUT',path.parent):
                r=base.audit(c)
            y,A,q=c['y'],c['A'],c['q']
        assert (c['seed'],c['depth'],c['epochs'],c['flops'])==(0,9,226,999999694280982528)
        job=r['job']
        assert job not in text
        text[job]=np.asarray(read(path/'rows.json'))
        score=dict(job=job,source=source,key=c['key'],q=q,lr=c['lr'],wd=c['wd'],A=A,y=y,
                   decays=c['decays'],reuse=c['reuse'],active=sum(w>1e-10 for w in r['weights']),
                   cal=r['calibration_nll'],val=r['validation_nll'],gap=r['gap'])
        assert math.isfinite(score['cal']) and math.isfinite(score['val'])
        scores.append(score)
        if source=='new':
            files=jobs[job]['files']
            expected=config('u10',9,*[round(c[k]*100) for k in ('lr','wd','A','y')])
            assert q==.8 and c==dict(expected,source=files['q08.py'])
            for k,v in files.items():
                src=SRC/k
                if k=='q08.py' and digest(src)!=v:
                    src=OUT/'initial'/k
                assert digest(src)==v
            seq=read(path/'complete.json')['snapshots']
            if c['reuse']:
                assert seq[:c['reuse']]==base.history.history(c['reuse'])
            assert all(s['job']==job for s in seq[c['reuse']:])
            for s,w in zip(seq,r['weights'],strict=True):
                snapshots.append(dict(job=job,epoch=s['anchor'],role=s['role'],weight=w,
                                      train_job=s['job'],cal=s['calib']['nll'],val=s['val']['nll']))
        return score
    old=[collect(base.history.OUT/f'y{y}_A{a}_q8','old') for y in (3,4) for a in (7,8)]
    controls=[collect(base.OUT/f'u10_d9_{k}','linear') for k in
              ('l140_w61_a85_y40','l140_w60_a85_y40','l140_w60_a78_y45','l140_w60_a80_y40')]
    baseline=controls[0]
    previous=min(old,key=lambda r:r['cal'])
    assert baseline['job']=='162997' and previous['job']=='161859'
    new=[]
    for jid,j in jobs.items():
        path=OUT/j['key']
        if not (path/'result.json').exists() or read(path/'result.json')['job']!=jid:
            continue
        log=Path(j['log']).read_text()
        assert 'VERIFIED '+j['key'] in log and 'succeeded' in log
        new.append(collect(path,'new'))
    ranked=sorted(old+new,key=lambda r:r['cal'])
    winner=ranked[0]
    pairs=[]
    def compare(a,b,kind):
        diff=text[a['job']]-text[b['job']]
        lo,hi=interval(diff,32)
        pairs.append(dict(kind=kind,job=a['job'],reference=b['job'],cal=a['cal']-b['cal'],
                          delta=float(diff.mean()),low=lo,high=hi))
    for r in new:
        compare(r,baseline,'linear_best')
        compare(r,previous,'old_best')
        for ref in controls:
            if all(r[k]==ref[k] for k in ('lr','wd','y')):
                if r['decays']==ref['decays']: compare(r,ref,'same_count')
                if r['A']==ref['A']: compare(r,ref,'same_A')
        for ref in ranked:
            if ref is r or (ref in new and r['job']<ref['job']): continue
            different=[k for k in ('lr','wd','A','y') if r[k]!=ref[k]]
            if len(different)==1: compare(r,ref,'vary_'+different[0])
    for ref in (baseline,previous):
        compare(winner,ref,'selected')
    write_csv('scores.csv',ranked+controls)
    write_csv('paired.csv',pairs)
    write_csv('snapshots.csv',snapshots)
    atomic_json(OUT/'summary.json',dict(selected=winner,new=len(new),previous=previous,linear=baseline,
                 scores=ranked,paired=pairs,report_job=os.environ['SLURM_JOB_ID']))
    lines=['# 固定 q = 0.8 的超参数搜索','',
           f'新增 {len(new)} / {len(set(j["key"] for j in jobs.values()))} 组已验证，另有 4 组历史 q = 0.8。固定 U = 10M、D9、C ≈ 10¹⁸ FLOPs、seed 0、单轨迹。每组 226 个快照先在校准集上拟合概率混合权重，再按校准 NLL 选配置。两个 NLL 均越小越好。','',
           '每轮目标频率为 A·max(0,(x−y)/(1−y))⁰·⁸，其中 x = (轮次−11)/215。前 10 轮含 warmup。只在训练前缀完全匹配时复用前 97 轮，预算包含复用部分。LR 和 WD 均为迁移公式的倍率。','',
           '## 按校准 NLL 选择的 q = 0.8 配方','',
           '作业 {job}，LR {lr:.2f}，WD {wd:.2f}，A {A:.2f}，y {y:.2f}，共 {decays} 次 decay，校准 NLL {cal:.6f}，验证 NLL {val:.6f}。'.format(**winner),'']
    for p,name in zip(pairs[-2:],['调优后的 q = 1','历史 q = 0.8']):
        lines.append(f'相对{name}（{p["reference"]}），验证 NLL 差值 {p["delta"]:+.6f}，文本配对 95% 区间 [{p["low"]:+.6f}, {p["high"]:+.6f}]。')
        lines.append('')
    lines+=['差值为本组减参照。按连续 32 行验证文本分块自助抽样 10,000 次。区间只反映固定模型下的验证文本波动，未覆盖训练种子与调参选择的不确定性。','']
    for title,rows in [('q = 0.8 的全部结果',ranked),('历史 q = 1 对照',controls)]:
        lines+=['## '+title,'','| 作业 | 来源 | LR | WD | A | y | decay | 校准 NLL | 验证 NLL |',
                '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            lines.append('| {job} | {tag} | {lr:.2f} | {wd:.2f} | {A:.2f} | {y:.2f} | {decays} | {cal:.6f} | {val:.6f} |'.format(tag='新增' if r['source']=='new' else '历史',**r))
        lines.append('')
    lines+=['## 与线性配方的配对对照','','| 控制条件 | q = 0.8 作业 | q = 1 作业 | 验证差值 | 95% 区间 |','|---|---|---|---:|---|']
    for p in pairs:
        if p['kind'] in ('same_count','same_A'):
            lines.append('| {name} | {job} | {reference} | {delta:+.6f} | [{low:+.6f}, {high:+.6f}] |'.format(name='同次数' if p['kind']=='same_count' else '同 A',**p))
    lines+=['','以上配对均固定 LR、WD、y。固定次数时调整 A，固定 A 时允许次数变化。','',
            '[评分](scores.csv) · [差值与区间](paired.csv) · [逐轮权重](snapshots.csv) · [训练命令](jobs.txt) · [运行记录](accounting.txt)']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print('VERIFIED',len(new),winner,pairs[-2:])

if __name__=='__main__':
    if sys.argv[1]=='status':
        status()
    else:
        report()
