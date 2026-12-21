"""Audit the q=1.2 search, compare aligned validation rows, and render the report."""
import os
import sys
from unittest.mock import patch
from pathlib import Path
import q08_report as common
from q12 import OUT, SRC, base, read, atomic_json, config, digest, grid

def report():
    import numpy as np
    from audit import interval
    assert os.environ['SLURM_JOB_ID']
    jobs=read(OUT/'jobs.json')
    text={}
    snapshots=[]
    def collect(folder, stage):
        c=read(folder/'config.json')
        with patch.object(base,'OUT',folder.parent):
            r=base.audit(c)
        jid=r['job']
        assert (c['seed'],c['depth'],c['epochs'],c['flops'])==(0,9,226,999999694280982528)
        assert c['data']==read(base.OUT/'u10_d9_l140_w61_a85_y40/config.json')['data']
        text[jid]=np.array(read(folder/'rows.json'))
        assert np.isfinite(text[jid]).all() and np.isfinite(r['calibration_nll'])
        if stage:
            assert c==config('u10',9,*[round(c[k]*100) for k in ('lr','wd','A','y')])
            assert c['q']==1.2 and jobs[jid]['stage']==stage
            assert all(digest(SRC/k)==v for k,v in jobs[jid]['files'].items())
            log=Path(jobs[jid]['log']).read_text()
            assert 'VERIFIED '+c['key'] in log and 'succeeded' in log
            seq=read(folder/'complete.json')['snapshots']
            if c['reuse']:
                assert seq[:c['reuse']]==base.history.history(c['reuse'])
            assert all(s['job']==jid for s in seq[c['reuse']:])
            for s,w in zip(seq,r['weights'],strict=True):
                snapshots.append(dict(job=jid,epoch=s['anchor'],role=s['role'],weight=w,
                                      train_job=s['job'],cal=s['calib']['nll'],val=s['val']['nll']))
        return dict(job=jid,stage=stage,**{k:c[k] for k in ('key','q','lr','wd','A','y','decays','reuse')},
                    active=sum(w>1e-10 for w in r['weights']),cal=r['calibration_nll'],val=r['validation_nll'],gap=r['gap'])
    refs=[collect(base.OUT/('u10_d9_'+k),0) for k in
        ('l140_w61_a85_y40','l140_w60_a85_y40','l140_w60_a78_y45','l140_w60_a85_y30')]
    q08=OUT.parent/'q08_tune'
    prev=collect(q08/read(q08/'summary.json')['selected']['key'],0)
    refs.append(prev)
    assert refs[0]['job']=='162997' and prev['job']=='164855'
    keys={j['key']:j['stage'] for j in jobs.values()}
    ranked=sorted([collect(OUT/k,s) for k,s in keys.items()],key=lambda r:r['cal'])
    assert len(grid())==len(ranked)==12 and len(snapshots)==12*226
    winner=ranked[0]
    first=next(r for r in ranked if r['stage']==1)
    assert first['job']==read(OUT/'refine.json')['anchor']
    pairs=[]
    def compare(a,b,kind):
        d=text[a['job']]-text[b['job']]
        lo,hi=interval(d,32)
        pairs.append(dict(kind=kind,job=a['job'],reference=b['job'],ref_q=b['q'],
                          delta_cal=a['cal']-b['cal'],delta=float(d.mean()),low=lo,high=hi))
    for a in ranked:
        for ref in (refs[0],prev):
            compare(a,ref,'baseline')
        for b in refs:
            if all(a[k]==b[k] for k in ('lr','wd','y')):
                if a['A']==b['A']: compare(a,b,'same_A')
                if a['decays']==b['decays']: compare(a,b,'same_count')
        if a['stage']==2: compare(a,first,'refine')
    common.write_csv('scores.csv',ranked)
    common.write_csv('references.csv',refs)
    common.write_csv('snapshots.csv',snapshots)
    common.write_csv('paired.csv',pairs)
    atomic_json(OUT/'summary.json',dict(selected=winner,first=first,linear=refs[0],
        previous=prev,scores=ranked,paired=pairs,report_job=os.environ['SLURM_JOB_ID']))
    lines=['# 固定 q = 1.2 的十二组实验','',
       '固定 U = 10M、D9（64,806,912 个非 embedding 参数）、C ≈ 10¹⁸ FLOPs、seed 0。每组单轨迹，训练预算计入复用的前缀。第 11 到 226 轮以 x = (i−11)/215 计算目标频率 `A * max(0, (x-y)/(1-y))^1.2`。当累计目标超过已执行的次数时，本轮做 decay。LR 和 WD 为迁移公式的倍率。','',
       '每条轨迹用 2,097,152 个校准 token 联合拟合全部 226 个快照的非负混合权重，权重和为 1。按校准 NLL 排序，用 9,998,336 个验证 token 报告结果。两个指标均越低越好。','',
       f'首轮 8 组中，作业 {first["job"]} 的校准 NLL 最低。第二轮围绕它补测 4 组。'+read(OUT/'refine.json')['reason'],'',
       '## 按校准集选出的配方','',
       '作业 {job}，LR {lr:.2f}，WD {wd:.2f}，A {A:.2f}，y {y:.2f}，共 {decays} 次 decay，校准 NLL {cal:.6f}，验证 NLL {val:.6f}。'.format(**winner),'']
    for p in pairs[:2]:
        lines+=['相对 q = {ref_q:g}（{reference}），验证 NLL 差值 {delta:+.6f}，文本配对 95% 区间 [{low:+.6f}, {high:+.6f}]。'.format(**p),'']
    lines+=['所有差值均为本次实验减历史参照。每 32 行验证文本分块配对自助抽样 10,000 次。区间仅衡量固定训练轨迹下的文本抽样波动，未覆盖跨种子和调参的不确定性。','',
       '[对比图](comparison.png) · [PDF](comparison.pdf) · [评分](scores.csv) · [配对差值](paired.csv) · [快照权重](snapshots.csv)','']
    for title,table in [('按校准 NLL 排序',ranked),('历史对照',refs)]:
        lines+=['## '+title,'','| 作业 | q | 轮次 | LR | WD | A | y | decay | 校准 NLL | 验证 NLL |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in table:
            lines.append('| {job} | {q:g} | {stage} | {lr:.2f} | {wd:.2f} | {A:.2f} | {y:.2f} | {decays} | {cal:.6f} | {val:.6f} |'.format(**r))
        lines.append('')
    lines+=['## 固定 LR、WD、y 后对比','','| 额外固定项 | q = 1.2 作业 | 对照 q | 对照作业 | 验证差值 | 95% 区间 |','|---|---|---|---|---:|---|']
    for p in pairs:
        if p['kind'] in ('same_count','same_A'):
            lines.append('| {name} | {job} | {ref_q:g} | {reference} | {delta:+.6f} | [{low:+.6f}, {high:+.6f}] |'.format(name='decay 次数' if p['kind']=='same_count' else 'A',**p))
    lines+=['','固定次数时调整 A，固定 A 时允许次数变化。','',
            '[第二轮设计](refine.json) · [作业与版本](jobs.json) · [训练命令](jobs.txt) · [资源记录](accounting.txt)']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print('VERIFIED',len(ranked),winner,pairs[:2])

if __name__=='__main__':
    with patch.object(common,'OUT',OUT):
        if sys.argv[1]=='status':
            common.status()
        else:
            report()
            import q12_plot
