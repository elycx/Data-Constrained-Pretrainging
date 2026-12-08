"""Plan equal-padded-FLOP two-branch experiments using the existing exact-token data."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproduction/cim_high"))
requested_u = int(os.environ.get("PREFIX_U", "20000000"))
if requested_u == 30_000_000:
    os.environ["LAW_U"] = str(requested_u)
    sys.path.insert(0, str(ROOT / "reproduction/u3040"))
elif requested_u != 20_000_000:
    raise ValueError(f"Unsupported data budget {requested_u}")

from cim_common import BASE, E, L, MODELS, U, schedule, targets_at

ORIGINAL_OUT = ROOT / "reproduction/outputs/u20_shared_prefix_c8e17"
JOINT_OUT = ROOT / f"reproduction/outputs/u{U//10**6}_shared_prefix_joint_c8e17"
BUDGET = 8 * 10**17
DEPTH = int(os.environ.get("PREFIX_DEPTH", 9))
def output_for_depth(depth):
    return ORIGINAL_OUT if U == 20_000_000 and depth == 9 else JOINT_OUT / f"d{depth}"


OUT = output_for_depth(DEPTH)
MODEL = next(m for m in MODELS if int(m["depth"]) == DEPTH)
ROW_COST = L * int(MODEL["train_flops_per_padded_token"])
TOTAL_ROWS = BUDGET // ROW_COST
BUDGETS = [300_000_000 * 2**i for i in range(6)]


def plan(fraction):
    prefix = round(TOTAL_ROWS * fraction / 100 / E) * E
    recipe = (TOTAL_ROWS + prefix) // 2
    assert prefix % E == 0 and 0 <= prefix < recipe
    executed = 2*recipe-prefix
    assert BUDGET-executed*ROW_COST < 2*ROW_COST
    return dict(fraction=fraction, prefix_rows=prefix, prefix_epochs=prefix//E,
                recipe_rows=recipe, recipe_epochs=targets_at(recipe)/U,
                branch_rows=recipe-prefix, executed_rows=executed,
                actual_flops=executed*ROW_COST, N=int(MODEL["N_paper"]))


def recipe_schedule(spec):
    half, ends, batches = schedule(spec["recipe_rows"])
    prefix = spec["prefix_rows"]
    adjusted = []
    for start, stop in batches:
        if start < prefix < stop:
            adjusted.extend([(start,prefix),(prefix,stop)])
        else:
            adjusted.append((start,stop))
    return half, ends, adjusted


def baseline(fraction):
    return [baseline_run(fraction,seed)[1] for seed in ((0,) if fraction==100 else (0,1))]


def baseline_run(fraction,seed):
    budget = BUDGET if fraction==100 else BUDGET//2
    rows = budget//ROW_COST
    run_id = f"d{DEPTH}_B{budget}_s{seed}"
    reference = BASE/"runs"/run_id/"complete.json"
    row = dict(run_id=run_id,depth=DEPTH,seed=seed,sequence_rows=rows,
               R=targets_at(rows)/U,N=int(MODEL["N_paper"]),budget_per_trajectory=budget)
    return row, reference if reference.exists() else OUT/"baseline_runs"/run_id/"complete.json"


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plans=[plan(f) for f in (0,20,40,60,80)]
    for spec in plans:
        _,_,batches=recipe_schedule(spec)
        assert all(a[1]==b[0] for a,b in zip(batches,batches[1:]))
        assert any(spec["prefix_rows"] in interval for interval in batches)
        print(spec)
    missing=[]
    for percent in (0,100):
        for path in baseline(percent):
            if not path.exists():
                assert U==30_000_000
                missing.append(path.parent.name)
                continue
            complete=json.loads(path.read_text())
            expected=TOTAL_ROWS if percent==100 else plans[0]["recipe_rows"]
            assert complete["rows"]==expected
            for snapshot in complete["snapshots"]:
                for split in ("calib","val"):
                    assert Path(snapshot[split]["path"]).stat().st_size==snapshot[split]["tokens"]*4
    (OUT/"plan.json").write_text(json.dumps(dict(U=U,C=BUDGET,models=plans,
        inference_budgets=BUDGETS,model=MODEL,missing_baselines=missing),indent=2)+"\n")


if __name__=="__main__":
    main()
