"""Compare calibration winners and rank all configurations within each budget."""
from q1_status import run,write,read,OUT,BUDGET,atomic_json
from audit import interval
import numpy as np
import os,csv
def text_rows(path):
    a=np.asarray(read(path/'rows.json'))
    assert a.shape==(4882,) and abs(a.mean()-read(path/'result.json')['validation_nll'])<1e-9
    return a
def main():
    assert os.environ['SLURM_JOB_ID']
    scores=run()
    states=read(OUT/'states.json')
    assert all(states[r['job']]['state']=='COMPLETED' and states[r['job']]['code']=='0:0' for r in scores)
    with (OUT/'snapshots.csv').open() as f:assert len(list(csv.DictReader(f)))==sum(s['epochs'] for s in scores)
    lines=['# 三档预算与 20M 追加实验 · 线性频率联合搜索','',
       '每组使用单条无分叉轨迹，seed 0。按模型计算包含注意力的每行 FLOPs，将训练预算向下取整到完整序列行。先训不足一轮的部分，随后每个完整 epoch 保存一个快照。只复用从头至该位置完全一致的模型、优化器、随机状态与预测。',
       '', '峰值倍率分别作用于各自 U、N 和训练轮数的迁移公式。200 次更新 warmup，所在轮余下部分 stable。之后 M 个完整轮次取 x = j/(M−1)，目标频率为 A·max(0,(x−y)/(1−y))。用有理数累计，累计频率大于此前 decay 次数时执行 decay。所有快照一起最小化校准集概率混合 NLL，权重非负且和为 1。有效数按权重大于 10⁻¹⁰ 计。','',
       '先按每个预算独立比较校准 NLL，再用获选配置报告验证 NLL。配对差值为获选配置减去参照，按 32 行验证文本分块，自助抽样 10,000 次。区间只反映验证文本抽样波动，未覆盖种子和超参数搜索的不确定性。','',
       '[所有配置](scores.csv) · [快照](snapshots.csv) · [配对区间](paired.csv) · [训练记录](jobs.txt) · [Slurm 用量](accounting.txt)']
    pairs=[];winners=[]
    names={'u10':'10M · 10¹⁸','u20':'20M · 10¹⁸','half':'10M · 5×10¹⁷','double':'20M · 2×10¹⁸'}
    for label in BUDGET:
        rr=[r for r in scores if r['label']==label]
        assert (1<=len(rr)<=6 if label=='double' else 10<=len(rr)<=12)
        for key in ('A','y','depth','lr','wd'):assert len({r[key] for r in rr})>=2
        top=rr[0];winners.append(top)
        assert min(rr,key=lambda r:r['cal'])==top
        a=text_rows(OUT/top['key'])
        refs={r['key']:OUT/r['key'] for r in rr[1:]}
        if label=='u10':
            refs.update(linear=OUT.parent/'u10_frequency/y2_d9_l140_w60_s0',power=OUT.parent/'u10_power_third/y3_A8_q8',middle=OUT.parent/'u10_periodic_starts/middle_stable/stable')
        for tag,path in refs.items():
            diff=a-text_rows(path);lo,hi=interval(diff,32)
            pairs.append(dict(label=label,selected=top['key'],reference=tag,delta=float(diff.mean()),low=lo,high=hi))
        lines+=['',f'## {names[label]} · {len(rr)} 组','',
        '| 作业 | N（M） | LR × | WD × | A | y | decay | 有效 / 总数 | 校准 NLL | 验证 NLL |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in rr:
            lines.append('| {job} | {nm:.2f} | {lr:.2f} | {wd:.2f} | {A:.2f} | {y:.2f} | {decays} | {active}/{epochs} | {cal:.6f} | {val:.6f} |'.format(nm=r['N']/1e6,**r))
        print('WINNER',label,top['key'],top['cal'],top['val'])
    write('paired.csv',pairs);write('winners.csv',winners)
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    atomic_json(OUT/'summary.json',dict(selected=winners,paired=pairs,report_job=os.environ['SLURM_JOB_ID']))
    print('VERIFIED',len(scores),'trials',sum(s['epochs'] for s in scores),'snapshots')
if __name__=='__main__':main()
