"""Validate final artifacts and connect the new evaluation to the archived grid."""
from launch import *
from datetime import datetime

def export(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def collect(stage):
    rows=[]
    for p in OUT.glob(f'*/result_{stage}.json'):
        r=read(p)
        s=r['unlimited']
        assert len(s['weights'])==s['k'] and min(s['weights'])>=0 and abs(sum(s['weights'])-1)<1e-9
        assert s['solver_gap']<=1e-7
        rows.append(dict(id=r['id'],label=r['label'],job=r['job'],flops=r['flops'],snapshots=s['k'],
                         calibration_nll=s['calibration_nll'],validation_nll=s['validation_nll'],**r['params']))
    rows.sort(key=lambda r:r['calibration_nll'])
    if rows: export(OUT/f'leaderboard_{stage}.csv',rows)
    return rows

def main():
    plan=read(OUT/'plan.json')
    first=collect('28')
    confirm=collect('60')
    extended=collect('96')
    full=collect('full')
    if not (OUT/'selected.json').exists():return
    winner=read(OUT/'selected.json')['winner']
    assert (extended or confirm)[0]['id']==winner
    names=['linear','original',winner]
    if not all((OUT/k/'result_full.json').exists() for k in names):return
    by_id={r['id']:r for r in full}
    old={int(q['I']):q for q in csv.DictReader((OLD/'calibration_selected.csv').open()) if q['scope']=='all'}
    scores={}
    for name in names:
        folder=OUT/name/'cycle'
        complete=read(folder/'complete.json')
        assert complete['rows']==plan['rows'] and by_id[name]['flops']==plan['flops']
        for split in ('calib','val'):
            assert (folder/f'{split}.f32.zst').stat().st_size==sum(s[split]['bytes'] for s in complete['snapshots'])
        table=read(folder/'scores.json')
        assert table['train_sha256']==sha(folder/'complete.json')
        scores[name]={q['I']:q['validation_nll'] for q in table['scores']}
        scores[name]['inf']=by_id[name]['validation_nll']
    rows=[]
    for i in [*plan['inference_budgets'],'inf']:
        vals=[scores[k][i] for k in names]
        rows.append(dict(I=i,archived_recipe=old[i]['group'] if i in old else None,
                archived_M1=float(old[i]['validation_nll']) if i in old else None,matched_linear=vals[0],
                original_ddss=vals[1],tuned_ddss=vals[2],delta_to_linear=vals[2]-vals[0],
                delta_to_original_ddss=vals[2]-vals[1]))
    export(OUT/'comparison.csv',rows)
    jobs=ledger()
    assert not any(active(j) for j in jobs)
    cost=sum(map(charged,jobs))
    assert cost<=CAP
    for r in first+confirm+extended+full:
        assert any(j['id']==r['job'] and j['state']=='COMPLETED' for j in jobs),r['job']
    summary=dict(winner=winner,screened=len(first),confirmed=len(confirm),extended=len(extended),full=full,
                 gpu_seconds=cost,gpu_hours=cost/3600,remaining_seconds=CAP-cost,comparison=rows,
                 finished=datetime.now().astimezone().isoformat())
    p=read(OUT/winner/'trial.json')['params']
    extra=f'再将其中 {len(extended)} 组续训到 96 轮，' if extended else ''
    txt=['# D13，2D + 2S 调度搜索','',
         f"初筛 {len(first)} 组，前缀后训练 28 轮。按校准集排名将 {len(confirm)} 组续训到 60 轮，{extra}选定 {winner}，继续使用原权重、优化器与数据顺序训练至总预算。全程使用 {cost/3600:.3f} GPU·小时，含两组对照和重试。",'',
         f"每条完整轨迹包含同一个 35 轮前缀，合计 {plan['flops']:,} FLOPs。前缀后有 113 个整轮和 6340 行尾段，尾段计入算力，沿用旧规则只取完整衰减轮末端快照。无限推理预算下用全部候选快照拟合非负、和为 1 的权重，线性组有 113 个，2D + 2S 有 57 个。有限预算沿用原贪心选择。配置与权重的选择仅用校准集，表中为验证 NLL。",'',
         "## 训练参数",'',
         f"每四轮依次进行两轮衰减、两轮恒定。倍率相对前缀的学习率与权重衰减。两次衰减峰值分别为 {p['peak']:.6g}、{p['peak']*p['second']:.6g}，最低倍率 {p['floor']:.6g}，幂指数 {p['power']:.6g}，余弦混合比例 {p['cosine']:.6g}。衰减轮 WD 从 {p['dwd0']:.6g} 线性变化到 {p['dwd1']:.6g}，恒定轮 LR 为 {p['slr']:.6g}，WD 为 {p['swd']:.6g}。本次选定的方案在各周期重复相同倍率。",'',
         "## 对照结果",'',
         '| I（GFLOPs/token） | 旧 M=1 | 同前缀线性 M=1 | 原 2D + 2S | 调参 2D + 2S | 相对线性差值 | 相对原 2D + 2S 差值 |',
         '|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        label='∞' if r['I']=='inf' else f"{r['I']/1e9:.1f}"
        legacy='—' if r['archived_M1'] is None else f"{r['archived_M1']:.6f}"
        txt.append(f"| {label} | {legacy} | {r['matched_linear']:.6f} | {r['original_ddss']:.6f} | {r['tuned_ddss']:.6f} | {r['delta_to_linear']:+.6f} | {r['delta_to_original_ddss']:+.6f} |")
    txt+=['','旧 M=1 为原网格每档校准集首选。旧实验已清理逐 token 预测，无限预算的线性对照为从本次相同前缀重跑的 D13-R35。负差值表示验证 NLL 降低。仅测一个前缀和一个数据顺序，未估计跨种子误差。']
    txt+=['','## 入围方案的全程检查','',
          '主方案在完整训练前锁定。下表按最终校准 NLL 排序，用于检查不同训练长度下的排名变化。','',
          '| 方案 | 校准 NLL | 验证 NLL |','|---|---:|---:|']
    for r in full:
        txt.append(f"| {r['id']} | {r['calibration_nll']:.6f} | {r['validation_nll']:.6f} |")
    txt[2:2]=[f"**主方案 {winner} 在无限推理预算下的验证 NLL 为 {rows[-1]['tuned_ddss']:.6f}**，比同前缀线性对照低 {-rows[-1]['delta_to_linear']:.6f}，比未调参的 2D + 2S 低 {-rows[-1]['delta_to_original_ddss']:.6f}。在 14.4 GFLOPs/token 下，使用 40 个快照，验证 NLL 为 {rows[-2]['tuned_ddss']:.6f}，比旧 M=1 存档低 {rows[-2]['archived_M1']-rows[-2]['tuned_ddss']:.6f}。", "", "![训练长度和推理算力对验证 NLL 的影响](comparison.png)", ""]
    txt+=['','## 复核记录','',
          '旧 M=1 的 D13-R35 在 14.4 GFLOPs/token 时得到 3.917046，本次同前缀线性重跑得到 3.920617。两个实验的前缀配置相同，实际训练轨迹有差异。不能把重跑的无限预算分数当成旧存档的原始分数。','',
          '完整训练的输入为 20M token。每条轨迹共 6085 次更新。主方案保留模型与优化器状态，包含 57 个衰减快照的逐 token 预测。抢占后的续训也计入实际 GPU 用量。','',
          '[初筛](leaderboard_28.csv) · [60 轮](leaderboard_60.csv) · [96 轮](leaderboard_96.csv) · [完整预算](leaderboard_full.csv) · [各推理预算](comparison.csv) · [选优记录](selected.json) · [Slurm 核账](status.json)']
    (OUT/'results.md').write_text('\n'.join(txt)+'\n')
    save(OUT/'final.json',summary)
if __name__=='__main__':main()
