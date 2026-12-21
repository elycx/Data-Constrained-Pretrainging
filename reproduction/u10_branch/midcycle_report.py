"""Cross-check held-out row means and summarize the middle-cycle ablations."""
import csv,json,statistics
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'outputs/u10_periodic_starts'
out=root/'midcycle'
def save(name,rows):
    path=out/name
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
def load(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
def verify():
    rows=load('weights.csv')
    scores={s['target_pct']:s for s in load('scores.csv')}
    summary=[]
    details=[]
    for label in ('30','40','50'):
        src=scores[label]
        r=json.loads((out/label/'result.json').read_text())
        vec=json.loads((out/label/'rows.json').read_text())
        source=[s for s in rows if s['target_pct']==label]
        assert len(source)==226 and [int(s['anchor']) for s in source]==list(range(1,227))
        assert str(r['source_job'])==src['source_job'] and abs(r['base']-float(src['val']))<1e-10
        for name,plan in r['plans'].items():
            assert len(vec[name])==len(vec['base'])==4882
            assert abs(statistics.fmean(vec[name])-plan['val'])<1e-10
            assert abs(plan['delta']-plan['val']+r['base'])<1e-10
            count=int(src['cycles'])+int(name=='all' and int(src['tail'])>0)
            cut=[i for i in range(1,count+1) if .4<=(i-.5)/count<=.6]
            assert cut==plan['cycles'] and count==plan['count']
            w=plan['weights']
            assert len(w)==226 and abs(sum(w)-1)<1e-10 and min(w)>=0 and plan['gap']<=1e-7
            change=dict(prefix=0.,earlier=0.,middle=0.,later=0.)
            for a,(s,new) in enumerate(zip(source,w),1):
                i=int(s['cycle'])
                old=float(s['weight'])
                removed=i in cut
                assert removed==(a in plan['anchors'])
                if removed:assert new==0
                part='prefix' if not i else 'earlier' if i<cut[0] else 'middle' if removed else 'later'
                change[part]+=new-old
                details.append(dict(start=label,mode=name,anchor=a,cycle=i,role=s['role'],excluded=int(removed),before=old,after=new))
            assert abs(sum(change.values()))<1e-10 and abs(change['middle']+plan['removed_mass'])<1e-10
            assert plan['fitted']==226-len(cut)*5 and plan['active']==sum(t>1e-10 for t in w)
            summary.append(dict(start=label,mode=name,cycles=count,first=cut[0],last=cut[-1],dropped=len(cut)*5,
                removed_active=plan['removed_active'],removed_mass=plan['removed_mass'],kept=plan['fitted'],
                active_before=r['base_active'],active_after=plan['active'],cal_before=src['cal'],cal_after=plan['cal'],
                val_before=r['base'],val_after=plan['val'],delta=plan['delta'],lo95=plan['lo95'],hi95=plan['hi95'],
                gap=plan['gap'],prefix_change=change['prefix'],earlier_change=change['earlier'],later_change=change['later'],job=r['job']))
    save('scores.csv',summary)
    save('weights.csv',details)
    lines=['# 2+3 中间周期的快照消融','',
        '固定每条原始训练轨迹，保留全部前缀。仅从拟合候选中排除周期中点 (i−0.5)/K 落在 [40%, 60%] 的完整周期，i 从 1 开始。每个被排除的周期含 2 个 decay 和 3 个 stable。主比较把尾部未完成周期计入 K，另以仅计算完整周期检查边界敏感性。','',
        '原始训练、模型和预测均未改动。50% 使用复测，首次试验已清理逐 token 预测。对剩余所有候选在 2,097,152 个校准 token 上从均匀权重开始重新拟合非负且和为 1 的概率混合权重。验证使用所有正权重，超过 1e-10 的个数仅作统计。基线复算逐行对齐 4,882 行、共 9,998,336 个验证 token。正差值表示移除后变差。区间由同一验证文本按 32 行分块配对自助抽样 10,000 次获得，只反映文本抽样波动。','']
    for mode,title in [('all','所有周期'),('full','仅完整周期')]:
        lines.extend(['## '+title,'','| 起点 | 排除周期 / 总周期 | 剩余候选 | 原权重占比 | 原 NLL | 新 NLL | 差值 | 配对 95% 区间 |','|---|---|---|---|---|---|---|---|'])
        for d in summary:
            if d['mode']==mode:
                lines.append('| {start}% | {first}–{last} / {cycles} | {kept} | {removed_mass:.2%} | {val_before:.6f} | {val_after:.6f} | {delta:+.6f} | [{lo95:+.6f}, {hi95:+.6f}] |'.format(**d))
        lines.append('')
    lines.append('[汇总表](scores.csv) · [全部权重](weights.csv) · [提交记录](jobs.txt) · [作业状态](accounting.txt)')
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[6:]))
if __name__=='__main__':verify()
