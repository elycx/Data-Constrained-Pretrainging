"""Depth screen and LR/WD follow-up at fixed per-recipe training FLOPs."""
import argparse
import csv
import json
import math
from pathlib import Path

import plan as base
from cim_common import atomic_json, digest

STUDY = base.OUT.with_name("u10_c1e18_stable_trunk_size_search")
ORIGINAL = base.OUT
BULK = Path("/cfs/homes/xcyle/project_artifacts/u10_c1e18_stable_trunk_size_search")
DEPTHS = (8,9,10,11,12,13)
CENTER = 4


def read(path):
    return json.loads(path.read_text())


def folder(depth):
    return ORIGINAL if depth==13 else STUDY/f"d{depth}"


def prepare():
    sources = {file:digest(Path(__file__).with_name(file))
               for file in ("size_search.py","size_run.sh","worker.py","plan.py")}
    catalog = {}
    for depth in DEPTHS:
        dest=folder(depth)
        if depth<13:
            # Use the same frozen compute/data/schedule formulas as the D13 control.
            base.DEPTH,base.OUT,base.PLAN = depth,dest,dest/"plan.json"
            base.freeze()
        p=read(dest/"plan.json")
        assert p["arch"]["depth"]==depth and p["groups"][CENTER]["lr"]==.8 and p["groups"][CENTER]["wd"]==1.
        catalog[str(depth)] = digest(dest/"plan.json")
    record=dict(depths=DEPTHS,center_index=CENTER,plans=catalog,sources=sources,
                selection="Rank depths by the lowest calibration NLL among the three center-cell suffixes; promote two. Break ties by depth.",
                objective="Lowest calibration NLL over all measured sizes and schedules. Validation is held out.")
    path=STUDY/"study.json"
    if path.exists():
        assert read(path)==json.loads(json.dumps(record))
    else:
        atomic_json(path,record)


def get_plan(depth):
    p=folder(depth)/"plan.json"
    frozen=read(STUDY/"study.json")
    assert digest(p)==frozen["plans"][str(depth)]
    return read(p)


def results(depth,indices):
    plan=get_plan(depth)
    rows=[]
    for i in indices:
        group=plan["groups"][i]
        source=folder(depth)/group["id"]
        r=read(source/"results.json")
        assert r["identity"]==dict(plan=digest(folder(depth)/"plan.json"),group=group["id"])
        for a,s in zip(plan["arms"],r["results"],strict=True):
            pct=round(a["suffix_fraction"]*100)
            sfit=read(source/"scores"/f"suffix{pct}"/"result.json")
            assert sfit["identity"]==r["identity"] and sfit["k"]==len(sfit["weights"])==a["k"]
            assert math.isclose(sum(sfit["weights"]),1.,abs_tol=1e-9) and sfit["solver_gap"]<=1e-7
            assert sfit["calibration_nll"]==s["calibration_nll"] and sfit["validation_nll"]==s["validation_nll"]
            assert a["trunk_rows"]+a["k"]*base.E==plan["rows"]
            rows.append(dict(depth=depth,N=plan["arch"]["N"],group=i,lr=group["lr"],wd=group["wd"],suffix_pct=pct,
                             actual_suffix_pct=100*a["actual_fraction"],trunk_epochs=base.targets_at(a["trunk_rows"])/base.U,
                             snapshots=a["k"],train_flops=plan["actual_flops"],calibration_nll=s["calibration_nll"],
                             validation_nll=s["validation_nll"]))
    return rows


def choose():
    rows=[min(results(d,[CENTER]),key=lambda r:r["calibration_nll"]) for d in DEPTHS]
    rows.sort(key=lambda r:(r["calibration_nll"],r["depth"]))
    top=[r["depth"] for r in rows[:2]]
    record=dict(study_sha256=digest(STUDY/"study.json"),depths=top,center_winners=rows)
    p=STUDY/"selected.json"
    if p.exists():
        assert read(p)==record
    else:
        atomic_json(p,record)
    return top


def run(depth,i):
    import worker
    frozen=read(STUDY/"study.json")
    for file,sha in frozen["sources"].items():
        assert digest(Path(__file__).with_name(file))==sha
    p=get_plan(depth)
    dest=folder(depth)
    group=dest/p["groups"][i]["id"]
    group.mkdir(parents=True,exist_ok=True)
    if depth!=13 or i!=CENTER:
        bulk=BULK/f"d{depth}"/p["groups"][i]["id"]/"cycle"
        bulk.mkdir(exist_ok=True,parents=True)
        link=group/"cycle"
        if not link.exists(): link.symlink_to(bulk,target_is_directory=True)
        assert link.resolve()==bulk
    worker.OUT,worker.PLAN=dest,dest/"plan.json"
    worker.main(i)


def report():
    selected=choose()
    rows=[r for d in DEPTHS for r in results(d,range(9) if d in selected else [CENTER])]
    rows.sort(key=lambda r:(r["calibration_nll"],r["depth"],r["group"],r["suffix_pct"]))
    assert len(rows)==len({(r["depth"],r["group"],r["suffix_pct"]) for r in rows})==66
    with (STUDY/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    b=rows[0]
    lines=["# U=10M、C=1e18 的模型尺寸与 stable 主干侧枝搜索","",
           f'共评估 6 个模型尺寸、66 个配置。按 calibration NLL 选择的方案为 **D{b["depth"]}（{b["N"]:,} 个非嵌入参数）**，'
           f'后缀比例 {b["suffix_pct"]}%，peak LR {b["lr"]:.1f}×，peak WD {b["wd"]:.1f}×。'
           f'在 I=∞ 下，{b["snapshots"]} 个侧枝末端的 validation NLL 为 **{b["validation_nll"]:.6f}**。',"",
           "## 相同学习率和权重衰减下的尺寸比较","",
           "每个尺寸均取 LR 0.8×、WD 1.0×。单元格为各后缀比例的 validation NLL，首选后缀只由 calibration 决定。","",
           "| 深度 | 非嵌入参数 | 后缀 25% | 后缀 50% | 后缀 75% | 校准首选后缀 |",
           "|---:|---:|---:|---:|---:|---:|"]
    for d in DEPTHS:
        center=sorted([r for r in rows if r["depth"]==d and r["group"]==CENTER],key=lambda r:r["suffix_pct"])
        winner=min(center,key=lambda r:r["calibration_nll"])
        lines.append(f'| D{d} | {winner["N"]:,} | '+" | ".join(f'{r["validation_nll"]:.6f}' for r in center)+f' | {winner["suffix_pct"]}% |')
    for d in selected:
        lines+=["",f"## D{d} 的完整搜索","",
                "| Peak LR | Peak WD | 后缀 25% | 后缀 50% | 后缀 75% |","|---:|---:|---:|---:|---:|"]
        for i in range(9):
            cells=sorted([r for r in rows if r["depth"]==d and r["group"]==i],key=lambda r:r["suffix_pct"])
            lines.append(f'| {cells[0]["lr"]:.1f} | {cells[0]["wd"]:.1f} | '+" | ".join(f'{r["validation_nll"]:.6f}' for r in cells)+" |")
    lines+=["","每组的数据预算为 10M 个唯一训练 token。训练预算按包含 attention 的实际行 FLOPs 截断至 1e18 以内，主干和所有侧枝均计入。"
            "每个锚点继承主干的权重、优化器和 RNG，侧枝训练 1 epoch；相邻锚点间隔 1 epoch。三个目标后缀比例均按完整侧枝数取整。"
            "主干 stable LR 等于峰值，WD 为峰值的 85%；侧枝 LR 线性降至峰值的 8%，WD 从峰值的 70% 线性增至峰值。各尺寸分别用自己的 10M 等预算超参数基准。","",
            "每个方案使用全部侧枝末端，在 calibration 上拟合概率集成权重。第二阶段仅将初筛前两名扩展到全部 LR 和 WD；其他尺寸的 LR/WD 交互尚未检验。整轮均为 seed 0。"]
    (STUDY/"results.md").write_text("\n".join(lines)+"\n")
    print(b)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["prepare","screen","select","refine","report"])
    cli.add_argument("index",type=int,nargs="?",default=0)
    args=cli.parse_args()
    if args.action=="prepare": prepare()
    elif args.action=="select": print(choose())
    elif args.action=="screen": run(DEPTHS[args.index],CENTER)
    elif args.action=="refine":
        top=read(STUDY/"selected.json")["depths"]
        remaining=[i for i in range(9) if i!=CENTER]
        run(top[args.index//8],remaining[args.index%8])
    else: report()
