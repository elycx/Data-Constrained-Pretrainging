"""Rescore archived 1-epoch arms at exactly the same 15 positions as the 2-epoch endpoint pool."""
import csv
import os
from pathlib import Path
import sys
from design import OUT
from cim_common import atomic_json, digest
from cycle_grid import runtime
from cycle_start_transfer import read_json
from macro_worker import score

dest=OUT/"trials"/sys.argv[1]
cfg=read_json(dest/"trial.json")
runtime.check_sources(read_json(OUT/"plan.json"))
rows=[]
for trial in cfg["cohort"]:
    run=OUT/"trials"/trial
    definition=read_json(run/"trial.json")
    source=Path(definition.get("archive",run/"cycle"))
    saved=read_json(source/"complete.json")["snapshots"][:30]
    assert [s["cycle"] for s in saved]==list(range(1,31))
    folder=dest/"by_trial"/trial/"cycle"
    folder.mkdir(parents=True,exist_ok=True)
    for split in runtime.SPLITS:
        name=f"{split}.f32.zst"
        link=folder/name
        if not link.exists():
            link.symlink_to(source/name)
        assert link.resolve()==(source/name).resolve()
    snaps=[dict(s,trained_epochs=s["cycle"],role="end") for s in saved[1::2]]
    fit=score(snaps,folder,"equal_cost_30e_15snap",30,dict(id=trial,result_sha256=digest(run/"result.json")))
    rows.append(dict(trial=trial,label=definition["label"],seed=definition["seed"],k=15,epochs=30,
                     calibration_nll=fit["calibration_nll"],validation_nll=fit["validation_nll"]))
rows.sort(key=lambda r:(r["seed"],r["calibration_nll"]))
with (dest/"comparison.csv").open("w",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
atomic_json(dest/"audit_result.json",dict(scored=len(rows),sha256=digest(dest/"comparison.csv"),job=os.environ["SLURM_JOB_ID"]))
