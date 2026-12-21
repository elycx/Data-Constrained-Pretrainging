"""Audit and compare twelve 20M trials against four earlier trials."""
import os,sys
from unittest.mock import patch
import numpy as np
from audit import interval
from q_sweep import Sweep, base, large, read, atomic_json, digest
import q08_report as common

def main(exp):
    assert os.environ['SLURM_JOB_ID'] and exp.big
    out=exp.out
    jobs=read(out/'jobs.json')
    text={}
    snapshots=[]
    def collect(path,stage):
        c=read(path/'config.json')
        with patch.object(base,'OUT',path.parent):
            r=base.audit(c)
        jid=r['job']
        assert c['U']==20_000_000 and c['C']==3*10**18 and c['seed']==0
        assert .99999*c['C']<c['flops']<=c['C'] and c['data']==exp.cases['t01']['data']
        text[jid]=np.array(read(path/'rows.json'))
        assert np.isfinite(text[jid]).all() and np.isfinite(r['calibration_nll'])
        if stage:
            assert c==exp.cases[path.name] and c['q']==exp.q
            job=jobs[jid]
            assert job['key']==c['key'] and job['files']==exp.sources
            assert digest(path/'config.json')==job['config_sha256']
            log=(base.ROOT/f'slurm-{jid}.out').read_text()
            assert 'VERIFIED '+c['key'] in log and 'succeeded' in log
            seq=read(path/'complete.json')['snapshots']
            if c['reuse']:
                assert seq[:c['reuse']]==exp.history().history(c['reuse'])
            start=c['reuse']
            if job.get('part')=='last':
                marker=read(path/'split.json')
                start=marker['completed']
                assert start==round(c['epochs']*.5)
                assert jobs[marker['job']]['part']=='first'
                assert all(s['job']==marker['job'] for s in seq[:start])
                for name,sha in job['split_files'].items():
                    assert digest(base.SRC/name)==sha
            assert all(s['job']==jid for s in seq[start:])
            for s,w in zip(seq,r['weights'],strict=True):
                snapshots.append(dict(job=jid,key=c['key'],epoch=s['anchor'],role=s['role'],weight=w,
                                      train_job=s['job'],cal=s['calib']['nll'],val=s['val']['nll']))
        return dict(job=jid,stage=stage,**{k:c[k] for k in ('key','q','U','C','N','depth','flops','lr','wd','peak_lr','peak_wd','A','y','decays','epochs','first','reuse')},
                    active=sum(w>1e-10 for w in r['weights']),cal=r['calibration_nll'],val=r['validation_nll'],gap=r['gap'])
    refs=sorted([collect(large.OUT/k,0) for k in large.CASES],key=lambda r:r['cal'])
    ranked=sorted([collect(out/k,1 if int(k[1:])<=8 else 2) for k in exp.cases],key=lambda r:r['cal'])
    assert len(ranked)==12 and len(snapshots)==sum(r['epochs'] for r in ranked)
    winner=ranked[0]
    second=read(out/'second.json')
    first=next(r for r in ranked if r['job'] in second['available'])
    assert first['job']==second['anchor']
    pairs=[]
    def compare(a,b,kind):
        d=text[a['job']]-text[b['job']]
        lo,hi=interval(d,32)
        pairs.append(dict(kind=kind,job=a['job'],reference=b['job'],delta_cal=a['cal']-b['cal'],
                          delta=float(d.mean()),low=lo,high=hi))
    for a in ranked:
        for ref in refs:compare(a,ref,'historical')
        if a['stage']==2:compare(a,first,'refine')
        if a!=winner:compare(winner,a,'selected')
    with patch.object(common,'OUT',out):
        common.write_csv('scores.csv',ranked)
        common.write_csv('references.csv',refs)
        common.write_csv('snapshots.csv',snapshots)
        common.write_csv('paired.csv',pairs)
    atomic_json(out/'summary.json',dict(selected=winner,first=first,reference=refs[0],
        scores=ranked,paired=pairs,report_job=os.environ['SLURM_JOB_ID']))
    lines=[f'# U = 20M、C = 3×10¹⁸、q = {exp.q:g} 的十二组调优','',
           '每组使用单条训练轨迹，seed 0，含注意力的实际训练 FLOPs 按整行向下取整。LR 和 WD 为各自迁移公式的倍率。模型大小、数据、优化器和此前训练步骤完全匹配时复用前缀，预算包含复用部分。每组独立拟合全部快照的概率混合权重，系数非负、和为 1。','',
           '按 2,097,152 个校准 token 上的 NLL 排序，报告 9,998,336 个验证 token 上的 NLL。两者均越低越好。首轮 8 组，第二轮 4 组，历史参照不计入这 12 组。','',
           exp.spec['reason'], '',second['reason'],'',
           '## 按校准集选出的配方','',
           '作业 {job}（{key}），D{depth}，LR {lr:.5f}，WD {wd:.5f}，A {A:.5f}，y {y:.5f}，{decays} 次 decay，校准 NLL {cal:.6f}，验证 NLL {val:.6f}。'.format(**winner),'',
           '相对历史校准集最优作业 {reference}，验证 NLL 差值 {delta:+.6f}，文本配对 95% 区间 [{low:+.6f}, {high:+.6f}]。'.format(**pairs[0]),'',
           '差值为新增实验减历史参照。按连续 32 行验证文本分块配对自助抽样 10,000 次。区间没有涵盖训练种子和超参数选择的不确定性。','',
           '[对比图](comparison.png) · [PDF](comparison.pdf) · [完整参数与评分](scores.csv) · [配对差值](paired.csv) · [逐轮权重](snapshots.csv)','']
    for title,table in [('新增 12 组',ranked),('历史 4 组',refs)]:
        lines+=['## '+title,'','| 编号 | 作业 | D | LR | WD | A | y | decay / 总轮数 | 校准 NLL | 验证 NLL |',
                '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in table:
            lines.append('| {key} | {job} | {depth} | {lr:.5f} | {wd:.5f} | {A:.5f} | {y:.5f} | {decays}/{epochs} | {cal:.6f} | {val:.6f} |'.format(**r))
        lines.append('')
    lines+=['[首轮参数](first.json) · [第二轮参数](second.json) · [作业与版本](jobs.json) · [训练命令](jobs.txt) · [用量](accounting.txt)']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print('VERIFIED',len(ranked),len(snapshots),winner,pairs[0])
    import q_sweep_plot

if __name__=='__main__':main(Sweep(sys.argv[1]))
