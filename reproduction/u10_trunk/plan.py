"""Freeze the 10M-token, 1e18-FLOP stable-trunk experiment."""
import itertools
import json
import math
import subprocess
from pathlib import Path

from cim_common import L, ROOT, atomic_json, digest
from cycle_budget_1e18 import model

OUT = ROOT / "reproduction/outputs/u10_c1e18_stable_trunk"
DATA = ROOT / "reproduction/outputs/data"
PLAN = OUT / "plan.json"
U = 10_000_000
C = 10**18
E = math.ceil(U/L)
DEPTH = 13
BATCH = 30


def targets_at(rows):
    epochs, remainder = divmod(rows, E)
    return epochs*U + min(U,remainder*L)


def freeze():
    arch = model(DEPTH)
    rows = C // arch["row_flops"]
    whole, leading = divmod(rows, E)
    recipe = targets_at(rows)/U
    n = arch["N"]
    elr = 3.953e4 * U**-1.0141 * n**.2735 * recipe**.1199
    wd = 107.5 * U**-.8702 * n**.3978 * recipe**.6600
    arms = []
    for frac in (.25,.50,.75):
        k = round(frac * rows / ((1+frac)*E))
        trunk_rows = rows-k*E
        first, last = whole-2*k+1, whole-k
        assert first >= 1 and leading+last*E == trunk_rows
        assert last-first+1 == k and (trunk_rows+k*E)*arch["row_flops"]<=C
        arms.append(dict(suffix_fraction=frac, actual_fraction=k*E/trunk_rows,
                         first=first,last=last,k=k,trunk_rows=trunk_rows))
    groups = [dict(index=i, lr=lr, wd=w, id=f"lr{round(lr*100):03}_wd{round(w*100):03}")
              for i,(lr,w) in enumerate(itertools.product((.6,.8,1.),(.5,1.,1.5)))]
    manifest=json.loads((DATA.parent/"data_manifest.json").read_text())
    for split,meta in manifest.items():
        assert (DATA/f"{split}.bin").stat().st_size == 2*meta["tokens"]
        assert digest(DATA/f"{split}.bin")==meta["sha256"]
    assert manifest["train"]["tokens"]==U
    paths=["reproduction/u10_trunk/"+s for s in ("plan.py","worker.py","run.sh")]
    paths+=["upstream/train.py","reproduction/cim_common.py","reproduction/cim_high/cim_train.py",
            "reproduction/cycle_grid/runtime.py","reproduction/cycle_budget_1e18.py",
            "reproduction/cycle30_search/macro_worker.py","reproduction/cim_fine/cim_select.py"]
    result=dict(U=U,C=C,arch=arch,rows=rows,actual_flops=rows*arch["row_flops"],whole=whole,
                leading=leading,rows_per_epoch=E,transfer_epochs=recipe,base_elr=elr,base_wd=wd,
                base_lr_multiplier=elr/wd,seed=0,batch=BATCH,warmup_updates=200,groups=groups,arms=arms,
                data=manifest,torch="2.14.0+cu130",git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                source_sha256={s:digest(ROOT/s) for s in paths},
                schedule="200-update linear warmup; stable LR = peak, stable WD = .85*peak; linear branch LR peak to .08*peak, WD .70*peak to peak. Full optimizer/model/RNG inherited and restored. First optimizer step of each branch uses its peak LR, last its floor.",
                accounting="Each arm uses trunk_rows plus one complete epoch for each endpoint. Train an identical main path only once per LR/WD; score only the suffix anchors of its own arm.",
                objective="All decay endpoints; simplex weights and schedule selected on calibration, report validation NLL.")
    if PLAN.exists():
        assert json.loads(PLAN.read_text())==result
    else:
        atomic_json(PLAN,result)
    print(rows,result["actual_flops"],arms)


if __name__=="__main__":
    freeze()
