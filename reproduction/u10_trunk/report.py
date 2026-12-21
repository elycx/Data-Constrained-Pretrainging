"""Summarize the frozen three-factor grid after all fits are available."""
import csv
import json
import math
from pathlib import Path
from plan import OUT, PLAN, targets_at


def read(path):
    return json.loads(path.read_text())


def main():
    plan=read(PLAN)
    rows=[]
    for group in plan["groups"]:
        folder=OUT/group["id"]
        results=read(folder/"results.json")["results"]
        assert len(results)==len(plan["arms"])
        for a,r in zip(plan["arms"],results,strict=True):
            pct=round(100*a["suffix_fraction"])
            score=read(folder/"scores"/f"suffix{pct}"/"result.json")
            assert r["k"]==score["k"]==len(score["weights"])==a["k"]
            assert r["actual_flops"]==(r["trunk_rows"]+r["k"]*plan["rows_per_epoch"])*plan["arch"]["row_flops"]
            assert r["calibration_nll"]==score["calibration_nll"] and r["validation_nll"]==score["validation_nll"]
            assert math.isclose(sum(score["weights"]),1,abs_tol=1e-9) and score["solver_gap"]<=1e-7
            rows.append(dict(lr_multiplier=r["lr"],wd_multiplier=r["wd"],suffix_percent=pct,
                             trunk_epochs=targets_at(r["trunk_rows"])/plan["U"],snapshots=r["k"],
                             actual_suffix_percent=100*r["actual_fraction"],train_flops=r["actual_flops"],
                             calibration_nll=r["calibration_nll"],validation_nll=r["validation_nll"]))
    assert len({(r["lr_multiplier"],r["wd_multiplier"],r["suffix_percent"]) for r in rows})==27
    rows.sort(key=lambda r:r["calibration_nll"])
    with (OUT/"comparison.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best=rows[0]
    by_key={(r["lr_multiplier"],r["wd_multiplier"],r["suffix_percent"]):r for r in rows}
    text=["# U=10M、C=1e18 的 stable 主干与线性 decay 侧枝","",
          f'按 calibration 选择，首选的后缀比例是 {best["suffix_percent"]}%，peak LR 为 {best["lr_multiplier"]:.1f}×，peak WD 为 {best["wd_multiplier"]:.1f}×。'
          f'在 I=∞ 下，{best["snapshots"]} 个侧枝末端的 ensemble validation NLL 为 **{best["validation_nll"]:.6f}**。',"",
          "下表为 validation NLL。每行共用同一组 LR/WD、相同初始化和相同数据顺序。","",
          "| Peak LR 倍率 | Peak WD 倍率 | 后缀 25% | 后缀 50% | 后缀 75% |","|---:|---:|---:|---:|---:|"]
    for g in plan["groups"]:
        cells=[]
        for pct in (25,50,75):
            r=by_key[g["lr"],g["wd"],pct]
            val=f'{r["validation_nll"]:.6f}'
            cells.append(f"**{val}**" if r==best else val)
        text.append(f'| {g["lr"]:.1f} | {g["wd"]:.1f} | '+" | ".join(cells)+" |")
    text+=["","## 算力与训练方法","",
           f'固定 D13（{plan["arch"]["N"]:,} 个非嵌入参数）、seed 0、每次最多 240 条长度 2048 的序列。'
           f'每组训练 {plan["actual_flops"]:,} FLOPs，包含全部主干行和每条侧枝的完整 1 epoch。'
           '三个后缀比例按完整侧枝数取整。不同后缀方案在相同 LR/WD 下可以复用相同的数据顺序和主干锚点；每组独立核算其训练成本。',"",
           "| 目标后缀比例 | 主干 epoch | 实际后缀比例 | 侧枝数 |","|---:|---:|---:|---:|"]
    for a in plan["arms"]:
        text.append(f'| {a["suffix_fraction"]:.0%} | {targets_at(a["trunk_rows"])/plan["U"]:.3f} | {a["actual_fraction"]:.2%} | {a["k"]} |')
    text+=["",f'基础 LR 参数组倍率为 {plan["base_lr_multiplier"]:.6f}，基础 WD 为 {plan["base_wd"]:.6f}，'
           '由 U=10M、固定模型和完整等效训练预算计算。主干经 200 步 warmup 后维持 peak LR 和 0.85× peak WD。'
           '后缀中每过 1 epoch 分叉一次，继承权重与优化器状态，沿同一数据顺序训练接下来的 1 epoch；侧枝 LR 从峰值线性降至峰值的 8%，WD 从峰值的 70% 线性升至峰值。主干从分叉前保存的状态继续。',"",
           "每个方案用全部侧枝末端；在独立 calibration split 上拟合权重并选择配置，再报告 validation NLL。本轮只使用一个初始化和数据顺序。"]
    (OUT/"results.md").write_text("\n".join(text)+"\n")
    print(best)


if __name__=="__main__":
    main()
