"""Replace seed 1 of the U20 shared-prefix M=2 ensemble with a cold optimizer fork."""
import argparse
import hashlib
from pathlib import Path
import signal

import cycle_compare_c3e18 as compare
import cycle_shared_peak105 as base
from cim_common import DATA, ROOT, atomic_json, digest
from cycle_start_transfer import read_json

OUT = base.OUT.with_name("u20_c3e18_shared_m2_peak105_reset_s1")
PLAN = OUT / "plan.json"
KEEP, RESET = base.RUNS[1:]


def prepare():
    plan = read_json(base.PLAN)
    assert plan["cases"][base.CASE]["runs"] == [KEEP, RESET]
    assert plan["peak_lr_multiplier"] == 1.05
    for path, sha in plan["source_sha256"].items():
        assert digest(ROOT / path) == sha, path
    for path in (Path(__file__).resolve(), ROOT / "reproduction/slurm/cycle_shared_reset.sh"):
        plan["source_sha256"][str(path.relative_to(ROOT))] = digest(path)
    plan.update(parent_plan_sha256=digest(base.PLAN), comparison="Replace seed 1 with a fresh optimizer at cycle start.",
                retained_seed0_metadata=digest(base.OUT / KEEP / "cycle/complete.json"),
                prefix_checkpoint=read_json(base.RECOVERY))
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        atomic_json(PLAN, plan)
    prefix_dir = OUT / "shared-prefix"
    if not prefix_dir.exists():
        prefix_dir.symlink_to(base.PREFIX_DIR.parent, target_is_directory=True)
    assert prefix_dir.resolve() == base.PREFIX_DIR.parent
    source = base.OUT / KEEP / "cycle"
    retained = OUT / KEEP / "cycle"
    retained.mkdir(parents=True, exist_ok=True)
    record = read_json(source / "complete.json")
    assert record["identity"]["plan_sha256"] == plan["parent_plan_sha256"]
    assert record["identity"]["prefix_checkpoint_sha256"] == plan["prefix_checkpoint"]["sha256"]
    assert len(record["snapshots"]) == 56
    for split in ("calib", "val"):
        pack = source / f"{split}.f32.zst"
        last = record["snapshots"][-1][split]
        assert pack.stat().st_size == last["offset"] + last["bytes"]
        link = retained / pack.name
        if not link.exists():
            link.symlink_to(pack)
        assert link.resolve() == pack
    record["identity"] = dict(record["identity"], plan_sha256=digest(PLAN),
                              reused_from=str(source), source_identity=record["identity"])
    atomic_json(retained / "complete.json", record)


def seed_restart(runtime, spec, folder, identity, prefix):
    """Write a branch-local restart with the original model/RNG and a new MuonAdamW."""
    torch = runtime.torch
    path = Path(prefix["path"])
    assert path.stat().st_size == prefix["size"]
    with path.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == prefix["sha256"]
    state = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    assert state["identity"] == prefix["identity"] and state["completed"] == spec["prefix_updates"]
    assert not state["snapshots"] and state["optimizer"]["state"]
    ns = runtime.namespace(spec["depth"], spec["transfer_epochs"], spec["batch"])
    depth = spec["depth"]
    with torch.device("meta"):
        model = ns["GPT"](ns["GPTConfig"](n_layer=depth, n_head=depth, n_embd=64*depth))
        fresh = model.setup_optimizer(spec["lr_multiplier"], spec["wd"]).state_dict()
    assert not fresh["state"]
    for old, new in zip(state["optimizer"]["param_groups"], fresh["param_groups"], strict=True):
        assert {k:v for k,v in old.items() if k not in ("lr","weight_decay")} == {
            k:v for k,v in new.items() if k not in ("lr","weight_decay")}
    print("RESET_OPTIMIZER", len(state["optimizer"]["state"]), "->", len(fresh["state"]),
          "at prefix update", state["completed"], flush=True)
    state.update(optimizer=fresh, identity=identity)
    work = folder / "work"
    work.mkdir(parents=True, exist_ok=True)
    torch.save(state, work / "restart_0.pt")
    atomic_json(work / "restart.json", dict(slot=0, update=state["completed"], row=spec["prefix_rows"], snapshots=0))


def main(mode):
    if mode == "prepare":
        return prepare()
    from cycle_grid import runtime

    plan = read_json(PLAN)
    runtime.check_sources(plan)
    assert runtime.torch.__version__ == plan["torch"]
    assert all((DATA / f"{split}.bin").stat().st_size == info["tokens"]*2 for split,info in plan["data"].items())
    signal.signal(signal.SIGTERM, runtime.request_stop)
    compare.OUT, compare.PLAN, compare.PEAK = OUT, PLAN, base.PEAK
    prefix = plan["prefix_checkpoint"]
    if mode == "train":
        spec = plan["runs"][RESET]
        folder = compare.folder_for(RESET, spec)
        batches, first = compare.schedule(spec)
        assert first == prefix["updates"] == spec["prefix_updates"]
        identity = dict(plan_sha256=digest(PLAN), run=RESET, stage="cycle", peak=base.PEAK,
                        batch=spec["batch"], data_seed=spec["seed"], torch=plan["torch"],
                        optimizer_at_fork="fresh", prefix_checkpoint_sha256=prefix["sha256"],
                        prefix_complete_sha256=digest(base.PREFIX_DIR / "complete.json"))
        if not (folder / "complete.json").exists() and not runtime.restart_pointer(folder):
            seed_restart(runtime, spec, folder, identity, prefix)
        result = runtime.train_stage(spec, folder, spec["batch"], identity, batches, first, base.PEAK, None)
        assert [s["cycle"] for s in result["snapshots"]] == list(range(1, 57))
    else:
        compare.score(base.CASE, plan, runtime)
        original = base.read_scores(base.OUT, base.CASE)
        mixed = base.read_scores(OUT, base.CASE)
        records = []
        for budget in plan["inference_budgets"]:
            control, reset = original[budget], mixed[budget]
            assert control["actual_train_flops"] == reset["actual_train_flops"] and reset["candidates"] == 112
            records.append(dict(I=budget, k_control=control["k"], k_reset=reset["k"],
                                inherited_validation_nll=control["validation_nll"], reset_validation_nll=reset["validation_nll"],
                                reset_minus_inherited=reset["validation_nll"]-control["validation_nll"]))
        compare.write_csv(OUT / "comparison.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train", "score"))
    main(parser.parse_args().mode)
