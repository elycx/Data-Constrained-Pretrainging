"""Paper independent trajectories and true cycle forks at U20M, C=3e18."""
import argparse
import csv
import gc
import math
import signal

import cycle_budget_1e18 as paper
from cim_common import DATA, E, ROOT, U, atomic_json, digest
from cycle_budget_followup import batches_for
from cycle_grid.plan import INFERENCE, METHOD
from cycle_start_transfer import read_json

OUTPUTS = ROOT / "reproduction/outputs"
REFERENCE = OUTPUTS / "u20_cycle_grid_d12d14_c3e18_peak105"
OUT = OUTPUTS / "u20_c3e18_paper_vs_shared_m2m3"
PLAN = OUT / "plan.json"
BUDGET = 3 * 10**18
PEAK = 100
PREFIX = "shared-prefix"
RECIPE_SCRIPT = "reproduction/slurm/cycle_compare_c3e18.sh"


def freeze_plan():
    old_plan = REFERENCE / "plan.json"
    old = read_json(old_plan)
    data = read_json(DATA.parent / "data_manifest.json")
    assert data == old["data"]
    for split, item in data.items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == 2 * item["tokens"] and digest(path) == item["sha256"]
    gate = read_json(REFERENCE / "gpu_gate.json")
    assert gate["plan_sha256"] == digest(old_plan)
    sources = dict(old["source_sha256"])
    assert all(digest(ROOT / name) == sha for name, sha in sources.items())
    for name in (RECIPE_SCRIPT, "reproduction/cycle_compare_c3e18.py",
                 "reproduction/cycle_compare_c3e18_slurm.py", "reproduction/cycle_grid/plan.py",
                 "reproduction/cycle_grid/runtime.py", "reproduction/cycle_grid/score.py"):
        sources[name] = digest(ROOT / name)

    paper.BUDGET = BUDGET
    runs, cases = {}, {}
    for m in (2, 3):
        case = f"paper-m{m}"
        prescription = paper.paper_choice(m)
        names = []
        for seed in range(m):
            name = f"{case}-s{seed}"
            runs[name] = dict(paper.configuration(prescription["depth"], m, seed),
                              name=name, mode="independent")
            names.append(name)
        spec = runs[names[0]]
        cases[case] = dict(M=m, runs=names, paper_prescription=prescription, shared=False,
                           rows_per_run=spec["cycle_ends"][-1], cycles_per_run=spec["complete_cycles"],
                           actual_train_flops=m * spec["actual_train_flops"])

    original = next(g for g in old["groups"] if g["name"] == "d13-r35").copy()
    del original["budgets"]
    start = original["prefix_rows"]
    row_flops = original["row_flops"]
    assert original["prefix_epochs"] == 35 and original["transfer_epochs"] == 70
    prefix_flops = original["prefix_flops"]
    runs[PREFIX] = dict(original, name=PREFIX, mode="prefix", cycle_ends=[])
    branches = [f"shared-s{seed}" for seed in range(3)]
    for m in (2, 3):
        tail_rows = (BUDGET - prefix_flops) // (m * row_flops)
        cases[f"shared-m{m}"] = dict(M=m, runs=branches[:m], shared=True, rows_per_run=start + tail_rows,
                                   cycles_per_run=tail_rows // E,
                                   actual_train_flops=prefix_flops + m * tail_rows * row_flops)
    for seed, name in enumerate(branches):
        last = cases["shared-m2" if seed < 2 else "shared-m3"]["rows_per_run"]
        runs[name] = dict(original, name=name, mode="fork", seed=seed, prefix_source=PREFIX,
                          cycle_ends=[*range(start + E, last, E), last])
    for spec in runs.values():
        batches, first = schedule(spec)
        assert batches[0][0] == 0 and batches[first-1][1] == spec["prefix_rows"]
        assert all(a < b and b-a <= 240 for a, b in batches)
        assert all(b == next_a for (_, b), (next_a, _) in zip(batches, batches[1:]))
        assert spec["warmup_updates"] < first
        if "updates" in spec:
            assert spec["updates"] == len(batches)
        spec["updates"] = len(batches)
        spec["prefix_updates"] = first
        spec["batch"] = gate["depths"][str(spec["depth"])]["batch"]
    for case in cases.values():
        specs = [runs[name] for name in case["runs"]]
        row = case["rows_per_run"]
        assert len({s["seed"] for s in specs}) == case["M"]
        assert all(s["cycle_ends"][-1] >= row for s in specs)
        assert all((row - s["prefix_rows"]) // E == case["cycles_per_run"] for s in specs)
        assert 0 <= BUDGET - case["actual_train_flops"] < case["M"] * specs[0]["row_flops"]
    plan = dict(U=U, C=BUDGET, peak_lr_multiplier=PEAK/100, inference_budgets=list(INFERENCE),
                selection=METHOD, paper=paper.PAPER, torch=gate["torch"], data=data,
                source_sha256=sources, shared_reference_sha256=digest(old_plan), cases=cases, runs=runs,
                snapshots="Complete one-epoch cycles at or before each arm's compute cutoff.",
                fork="Inherit model, optimizer and RNG from one prefix. Vary only the post-fork data-order seed.",
                reuse="Shared M=3 uses the first 37 snapshots of both long M=2 branches. Its leftover partial cycle "
                      "contributes to the compute budget and produces no snapshot.",
                compute="Paper N uses nominal 6UNRM. Actual training FLOPs include attention and use exact row caps.")
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        atomic_json(PLAN, plan)
    for name, case in cases.items():
        spec = runs[case["runs"][0]]
        print(name, "d"+str(spec["depth"]), "Cprime", spec["prefix_flops"],
              "R", spec["transfer_epochs"], "cycles", case["cycles_per_run"], "flops", case["actual_train_flops"])


def schedule(spec):
    start = spec["prefix_rows"]
    ends = spec["cycle_ends"]
    batches = batches_for(start, ends) if ends else [(a, min(a+240, start)) for a in range(0, start, 240)]
    first = math.ceil(start / 240)
    return batches, first


def folder_for(name, spec):
    return OUT / name / ("prefix" if spec["mode"] == "prefix" else "cycle")


def prefix_identity(plan, name):
    return dict(plan_sha256=digest(PLAN), run=name, stage="prefix", torch=plan["torch"],
                batch=plan["runs"][name]["batch"])


def train(name, plan, runtime):
    spec = plan["runs"][name]
    folder = folder_for(name, spec)
    batches, first = schedule(spec)
    if spec["mode"] != "fork":
        prefix = OUT / name / "prefix"
        runtime.train_stage(spec, prefix, spec["batch"], prefix_identity(plan, name),
                            batches[:first], 0, None, None)
        if spec["mode"] == "prefix":
            return
        gc.collect()
        runtime.torch.cuda.empty_cache()
        source = name
    else:
        source = spec["prefix_source"]
        prefix = folder_for(source, plan["runs"][source])
    if runtime.STOP:
        raise SystemExit(75)
    provenance = read_json(prefix / "complete.json")
    assert provenance["identity"] == prefix_identity(plan, source) and provenance["updates"] == first
    pointer = runtime.restart_pointer(prefix)
    assert pointer["update"] == first and pointer["row"] == spec["prefix_rows"]
    identity = dict(plan_sha256=digest(PLAN), run=name, stage="cycle", torch=plan["torch"],
                    batch=spec["batch"], peak=PEAK, data_seed=spec["seed"],
                    prefix_complete_sha256=digest(prefix / "complete.json"))
    result = runtime.train_stage(spec, folder, spec["batch"], identity, batches, first, PEAK, prefix)
    assert [s["row"] for s in result["snapshots"]] == list(range(spec["prefix_rows"]+E, batches[-1][1]+1, E))


def candidates(case, plan):
    from cycle_grid import runtime

    snapshots = []
    for name in case["runs"]:
        spec = plan["runs"][name]
        folder = folder_for(name, spec)
        result = read_json(folder / "complete.json")
        source = spec.get("prefix_source", name)
        assert result["identity"]["plan_sha256"] == digest(PLAN)
        assert result["identity"]["prefix_complete_sha256"] == digest(OUT / source / "prefix/complete.json")
        eligible = [s for s in result["snapshots"] if s["row"] <= case["rows_per_run"]]
        assert len(eligible) == case["cycles_per_run"]
        for s in eligible:
            for split in runtime.SPLITS:
                assert runtime.pack_path(folder, split).stat().st_size >= s[split]["offset"] + s[split]["bytes"]
            snapshots.append(dict(s, run=name, seed=spec["seed"], id=f'{name}:c{s["cycle"]:03d}'))
    return snapshots


def score(name, plan, runtime):
    import numpy as np
    from cim_fine.cim_select import Fits, SOLVER
    from cycle_grid.score import greedy, validate_mixtures

    path = OUT / "evaluation" / name / "scores.json"
    if path.exists():
        assert read_json(path)["plan_sha256"] == digest(PLAN)
        return
    case = plan["cases"][name]
    spec = plan["runs"][case["runs"][0]]
    snapshots = candidates(case, plan)
    decode = spec["decode_flops"]

    def stopped():
        return runtime.STOP

    def read_logp(_, split, snap):
        return runtime.read_snapshot(folder_for(snap["run"], plan["runs"][snap["run"]]), split, snap)

    calibration = np.empty((len(snapshots), snapshots[0]["calib"]["tokens"]), dtype=np.float32)
    for i, snap in enumerate(snapshots):
        if stopped():
            raise SystemExit(75)
        calibration[i] = read_logp(None, "calib", snap)
        assert abs(-calibration[i].mean(dtype=np.float64) - snap["calib"]["nll"]) < 1e-9
    fits = Fits(calibration, [s["id"] for s in snapshots], path.parent / "fits")
    del calibration
    assert fits.backend == "cuda"
    caps = [min(len(snapshots), budget//decode) for budget in plan["inference_budgets"]]
    path_fits = greedy(fits, len(snapshots), max(caps), stopped)
    choices = []
    for inference, cap in zip(plan["inference_budgets"], caps, strict=True):
        best = min(path_fits[:cap], key=lambda item: item["loss"])
        selection = [(index, w) for index, w in zip(best["subset"], best["weights"], strict=True) if w > 0]
        subset, weights = zip(*selection, strict=True)
        assert 0 < len(subset) <= cap and math.isclose(sum(weights), 1., abs_tol=1e-10)
        members = [dict(run=snapshots[i]["run"], cycle=snapshots[i]["cycle"], weight=w,
                        single_validation_nll=snapshots[i]["val"]["nll"]) for i, w in selection]
        row = dict(case=name, M=case["M"], depth=spec["depth"], N=spec["N"], C_prime=spec["prefix_flops"],
                   peak_lr=PEAK/100, C=BUDGET, actual_train_flops=case["actual_train_flops"],
                   I=inference, actual_inference_flops=len(subset)*decode, k=len(subset), candidates=len(snapshots),
                   calibration_nll=best["loss"], members=members)
        choices.append((row, subset, weights))
    del fits
    runtime.torch.cuda.empty_cache()
    validation = validate_mixtures(None, choices, snapshots, read_logp, stopped)
    rows = [dict(row, validation_nll=float(value)) for (row, _, _), value in zip(choices, validation, strict=True)]
    atomic_json(path, dict(plan_sha256=digest(PLAN), method=METHOD, solver=SOLVER, scores=rows))
    print("COMPLETE_SCORE", name, len(snapshots), [(r["I"], r["k"], r["validation_nll"]) for r in rows])


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def report(plan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, curves, members = [], [], []
    figure, panels = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    comparison, summary = plt.subplots(figsize=(8, 5), layout="constrained")
    for (name, case), panel in zip(plan["cases"].items(), panels.flat, strict=True):
        result = read_json(OUT / "evaluation" / name / "scores.json")
        assert result["plan_sha256"] == digest(PLAN)
        records = result["scores"]
        for row in records:
            rows.append({key: value for key, value in row.items() if key != "members"})
            members.extend(dict(case=name, I=row["I"], **m) for m in row["members"])
        summary.plot([r["I"]/1e9 for r in records], [r["validation_nll"] for r in records], "o-", label=name)
        for run in case["runs"]:
            spec = plan["runs"][run]
            done = read_json(folder_for(run, spec) / "complete.json")
            snapshots = [s for s in done["snapshots"] if s["row"] <= case["rows_per_run"]]
            subset = [dict(case=name, run=run, cycle=s["cycle"], epoch=s["epoch"],
                           trajectory_flops=s["row"]*spec["row_flops"], validation_nll=s["val"]["nll"])
                      for s in snapshots]
            curves.extend(subset)
            panel.plot([r["trajectory_flops"]/1e18 for r in subset],
                       [r["validation_nll"] for r in subset], label=f'seed {spec["seed"]}')
        panel.axvline(spec["prefix_flops"]/1e18, color="0.4", linestyle="--", linewidth=1, label="Cycle start")
        panel.set(title=f'{name} · d{spec["depth"]}', xlabel="FLOPs on one trajectory (1e18)", ylabel="Validation NLL")
        panel.legend()
        panel.grid(alpha=.2)
    summary.set(xlabel="Inference compute (GFLOPs/token)", ylabel="Ensemble validation NLL",
                xticks=[i/1e9 for i in plan["inference_budgets"]])
    summary.legend()
    summary.grid(alpha=.25)
    figure.savefig(OUT / "validation_curves.png", dpi=160)
    comparison.savefig(OUT / "comparison.png", dpi=160)
    write_csv(OUT / "scores.csv", rows)
    write_csv(OUT / "members.csv", members)
    write_csv(OUT / "curves.csv", curves)
    best = [min((r for r in rows if r["I"] == i), key=lambda r: r["validation_nll"]) for i in plan["inference_budgets"]]
    atomic_json(OUT / "summary.json", dict(plan_sha256=digest(PLAN), best_by_inference=best, scores=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "train", "score", "report"))
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if args.mode == "plan":
        freeze_plan()
        return
    plan = read_json(PLAN)
    if args.mode == "report":
        report(plan)
        return
    from cycle_grid import runtime

    runtime.check_sources(plan)
    assert runtime.torch.__version__ == plan["torch"]
    assert all((DATA / f"{split}.bin").stat().st_size == 2*meta["tokens"] for split, meta in plan["data"].items())
    signal.signal(signal.SIGTERM, runtime.request_stop)
    {"train": train, "score": score}[args.mode](args.name, plan, runtime)


if __name__ == "__main__":
    main()
