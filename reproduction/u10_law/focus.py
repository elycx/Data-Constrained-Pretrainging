"""Add only the three LR 0.9 trajectories to the existing 1e18 study."""
import argparse
import math
from pathlib import Path

import dense_search
from experiment import BULK, OLD, OUT, ROOT, SRC, atomic_json, digest, read

BASE = OUT / "c10"
PLAN = BASE / "focus.json"
DEPTHS = (9, 10, 11)
GROUP = dict(index=9, lr=.9, wd=1., id="lr090_wd100")


def check_result(result, plan, lr, identity):
    assert result["identity"] == identity
    rows = result["results"]
    for arm, row in zip(plan["arms"], rows, strict=True):
        assert all(row[key] == value for key, value in arm.items())
        assert (row["depth"], row["N"], row["actual_flops"]) == (
            plan["arch"]["depth"], plan["arch"]["N"], plan["actual_flops"])
        assert row["lr"] == lr and row["wd"] == 1. and row["solver_gap"] <= 1e-7
        assert all(math.isfinite(row[key]) for key in ("calibration_nll", "validation_nll"))
    assert result["best"] == min(rows, key=lambda r: (r["calibration_nll"], r["k"]))


def prepare():
    original = read(OUT/"plan.json")
    updated = read(OUT/"updated_grid.json")
    assert updated["catalog"] == digest(OUT/"plan.json")
    tasks = []
    for depth in DEPTHS:
        base = BASE/f"d{depth}"
        p = read(base/"plan.json")
        assert digest(base/"plan.json") == original["depth_plans"][f"c10/d{depth}"]
        assert p["C"] == 10**18 and p["U"] == 10**7 and p["arch"]["depth"] == depth
        assert p["arms"] == dense_search.arms(p) and len(p["groups"]) == GROUP["index"]
        for name, sha in (original["source"] | updated["source"] | p["source_sha256"]).items():
            assert digest(ROOT/name) == sha, name
        for split, meta in p["data"].items():
            assert (ROOT/"reproduction/outputs/data"/f"{split}.bin").stat().st_size == meta["tokens"]*2
        assert p["groups"][7] == dict(index=7,lr=1.,wd=1.,id="lr100_wd100")
        for lr in (.9, 1.):
            archived = lr == 1. and depth in (9, 10)
            folder = OLD/f"d{depth}" if archived else base
            path = folder/(GROUP["id"] if lr == .9 else "lr100_wd100")/"results.json"
            if archived:
                assert digest(path) == original["archived"][str(path.relative_to(OLD))]
                identity = dict(catalog=digest(OLD/"plan.json"), depth=depth, group=7)
                check_result(read(path), p, lr, identity)
            elif lr == 1.:
                assert updated["extra_tasks"][19] == dict(budget="c10", depth=11, group=7)
            tasks.append(dict(depth=depth, lr=lr, wd=1., archived=archived,
                              result=str(path.relative_to(ROOT)), candidates=len(p["arms"])))
    spec = dict(C=10**18, U=10**7, inference="unrestricted", tasks=tasks, group=GROUP,
                catalog=digest(OUT/"plan.json"), updated=digest(OUT/"updated_grid.json"),
                source={f.name:digest(f) for f in (Path(__file__), SRC/"focus_run.sh")})
    if PLAN.exists():
        assert read(PLAN) == spec
    else:
        atomic_json(PLAN, spec)
    print("Checked",len(tasks),"configurations,",sum(t["candidates"] for t in tasks),"K candidates")


def study(depth, index):
    assert depth in DEPTHS and index == GROUP["index"]
    spec = read(PLAN)
    assert spec["catalog"] == digest(OUT/"plan.json") and spec["group"] == GROUP
    for name, sha in spec["source"].items():
        assert digest(SRC/name) == sha
    original = read(OUT/"plan.json")
    for name, sha in original["source"].items():
        assert digest(ROOT/name) == sha
    base = BASE/f"d{depth}"
    assert digest(base/"plan.json") == original["depth_plans"][f"c10/d{depth}"]
    p = read(base/"plan.json")
    dest = base/GROUP["id"]
    dest.mkdir(exist_ok=True)
    bulk = BULK/"c10"/f"d{depth}"/GROUP["id"]/"cycle"
    bulk.mkdir(exist_ok=True, parents=True)
    cycle = dest/"cycle"
    if not cycle.exists():
        cycle.symlink_to(bulk, target_is_directory=True)
    assert cycle.resolve() == bulk
    identity = dict(catalog=digest(PLAN), budget="c10", depth=depth, group=index)
    return p, GROUP, dest, cycle, identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare","train","score"])
    parser.add_argument("depth", type=int, choices=DEPTHS, nargs="?")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        dense_search.study = study
        print(args.action, "c10", args.depth, GROUP, flush=True)
        (dense_search.train if args.action == "train" else dense_search.evaluate)(args.depth, GROUP["index"])
