"""Continue the sweep winners and compare against the half-cycle recipe."""
import argparse
import csv
from pathlib import Path

from cim_common import E, L, ROOT, U, atomic_json, digest, schedule, targets_at
from cycle_budget_sweep import OUT as SWEEP_OUT, PLAN as SWEEP_PLAN
from cycle_compute_curve import BUDGET, SEED, training_hparams, train_cycles
from cycle_size_probe import MODELS
from cycle_start_transfer import BASELINE, BUDGETS, MODEL, read_json, write_csv

OUT = ROOT / "reproduction/outputs/u20_c5e17_cycle_budget_followup"
PLAN = OUT / "plan.json"
DEPTHS = (7, 8, 9)
ARMS = ("winner", "half")


def batches_for(start, ends):
    return [(a, min(a + 240, end))
            for begin, end in zip([0, start, *ends[:-1]], [start, *ends], strict=True)
            for a in range(begin, end, 240)]


def configuration(model, prefix_rows=None):
    depth = int(model["depth"])
    n = int(model["N_paper"])
    row_flops = L * int(model["train_flops_per_padded_token"])
    rows = BUDGET // row_flops
    start = rows // 2 if prefix_rows is None else prefix_rows
    ends = [*range(start + E, rows, E), rows]
    batches = batches_for(start, ends)
    reference_epochs = targets_at(rows) / U
    prefix_epochs = targets_at(start) / U
    transfer = reference_epochs if prefix_rows is None else 2 * prefix_epochs
    warmup = max(1, min(200, len(schedule(rows)[2]) // 10))
    assert rows - start >= 2 * E and warmup < next(i for i, (_, b) in enumerate(batches, 1) if b == start)
    return dict(depth=depth, N=n, U=U, M=1, seed=SEED, row_flops=row_flops,
                decode_flops=int(model["decode_budget_flops_per_token"]), reference_budget=BUDGET,
                prefix_rows=start, prefix_epochs=prefix_epochs, prefix_flops=start * row_flops,
                actual_train_flops=rows * row_flops, reference_epochs=reference_epochs,
                transfer_epochs=transfer, cycle_ends=ends, updates=len(batches), warmup_updates=warmup,
                **training_hparams(n, transfer))


def freeze_plan():
    with MODELS.open() as file:
        models = {int(row["depth"]): row for row in csv.DictReader(file)}
    models[8] = MODEL
    models = {str(d): models[d] for d in DEPTHS}
    data = read_json(SWEEP_PLAN)["data"]
    reference = BASELINE / "complete.json"
    historical = read_json(reference)
    spec = configuration(models["8"])
    assert historical["identity"]["common"]["data"] == data
    recipe = historical["identity"]["common"]["recipe"]
    assert recipe["N"] == spec["N"] and recipe["seed"] == SEED
    assert recipe["training_flops"] == spec["actual_train_flops"] and recipe["prefix_rows"] == spec["prefix_rows"]
    assert [snap["row"] for snap in historical["snapshots"]] == spec["cycle_ends"]
    plan = dict(models=models, data=data, inference_budgets=list(BUDGETS), sweep_plan_sha256=digest(SWEEP_PLAN),
                baseline_d8_sha256=digest(reference), baseline_d8_fit_sha256=digest(BASELINE / "weighted_greedy.json"),
                winner_rule="Lowest observed second-cycle validation NLL per depth, including comparable prior points.",
                ensemble_rule="Native snapshot pools, calibration-only weighted greedy, report validation NLL.")
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(PLAN, plan)
    for depth in DEPTHS:
        spec = configuration(models[str(depth)])
        print(depth, spec["prefix_epochs"], spec["actual_train_flops"], spec["updates"],
              len(spec["cycle_ends"]), spec["decode_flops"], flush=True)


def winner(depth, plan):
    assert digest(SWEEP_PLAN) == plan["sweep_plan_sha256"]
    summary = read_json(SWEEP_OUT / "summary.json")
    assert summary["new_points"] == 9
    return next(item["best"] for item in summary["depths"] if item["depth"] == depth)


def replay_first(source, source_path, folder, trainer, data, paths):
    spec = source["identity"]["spec"]
    first = source["snapshots"][0]
    if "calib" in first:
        return first["calib"]
    ends = spec["cycle_ends"][:1]
    batches = batches_for(spec["prefix_rows"], ends)
    assert len(batches) == first["update"] and ends[0] == first["row"]
    replay_spec = dict(spec, updates=len(batches), cycle_ends=ends, replay_source_sha256=digest(source_path))
    replay = folder / "replay_first"
    train_cycles(replay_spec, batches, replay, data, f'd{spec["depth"]}-replay-first', trainer,
                 spec["reference_epochs"], paths, calibration=True)
    snapshot = read_json(replay / "complete.json")["snapshots"][0]
    if snapshot["val"]["sha256"] == first["val"]["sha256"]:
        return snapshot["calib"]
    print("FIRST_CYCLE_CALIBRATION_UNVERIFIED",
          first["val"]["nll"], snapshot["val"]["nll"], flush=True)
    return None


def train(depth, arm):
    plan = read_json(PLAN)
    model = plan["models"][str(depth)]
    folder = OUT / f"d{depth}" / arm
    if depth == 8:
        import cim_train as trainer
    else:
        from cim_high import cim_train as trainer

    paths = (Path(__file__), MODELS, PLAN)
    if arm == "half":
        assert depth != 8, "Use the existing d8 half-cycle training"
        spec = configuration(model)
        initial = None
    else:
        best = winner(depth, plan)
        source_path = Path(best["manifest"])
        if source_path.parent == BASELINE:
            assert depth == 8 and digest(source_path) == plan["baseline_d8_sha256"]
            atomic_json(folder / "reused.json", dict(path=str(source_path), sha256=digest(source_path)))
            print("REUSE_FULL_D8", flush=True)
            return
        source = read_json(source_path)
        old = source["identity"]["spec"]
        assert source["identity"]["data"] == plan["data"] and old["N"] == int(model["N_paper"])
        assert old["depth"] == depth and old["seed"] == SEED and len(source["snapshots"]) == 2
        snapshot = source["snapshots"][1]
        assert snapshot["val"]["nll"] == best["validation_nll"] and old["seed"] == best["seed"]
        spec = configuration(model, old["prefix_rows"])
        assert all(spec[key] == old[key] for key in ("lr_multiplier", "wd", "transfer_epochs", "warmup_updates"))
        assert spec["cycle_ends"][:2] == old["cycle_ends"] and snapshot["row"] == old["cycle_ends"][-1]
        spec["continued_from"] = str(source_path)
        spec["continued_from_sha256"] = digest(source_path)
        state = source_path.with_name("resume.pt")
        assert state.is_file(), state
        first = replay_first(source, source_path, folder, trainer, plan["data"], paths)
        initial = (state, source, first)
    ends = spec["cycle_ends"]
    batches = batches_for(spec["prefix_rows"], ends)
    train_cycles(spec, batches, folder, plan["data"], f"d{depth}-{arm}", trainer,
                 spec["reference_epochs"], paths, calibration=True, initial=initial)


def fit_arm(depth, arm, plan):
    import numpy as np

    from cim_fine.cim_select import SOLVER, greedy
    from cim_select import mixture_audit
    from cycle_start_transfer_score import ProgressFits

    folder = OUT / f"d{depth}" / arm
    historical = depth == 8 and (arm == "half" or (folder / "reused.json").exists())
    training_path = (BASELINE if historical else folder) / "complete.json"
    training = read_json(training_path)
    model = plan["models"][str(depth)]
    spec = configuration(model) if historical else training["identity"]["spec"]
    assert [snap["row"] for snap in training["snapshots"]] == spec["cycle_ends"]
    assert spec["actual_train_flops"] == configuration(model)["actual_train_flops"]
    source = [snap for snap in training["snapshots"] if "calib" in snap]
    missing = len(training["snapshots"]) - len(source)
    assert missing <= 1 and (not missing or arm == "winner")
    for snap in source:
        for split in ("calib", "val"):
            meta = snap[split]
            path = Path(meta["path"])
            assert path.stat().st_size == 4 * meta["tokens"] and digest(path) == meta["sha256"]
    manifest = dict(training_sha256=digest(training_path), plan_sha256=digest(PLAN), solver=SOLVER,
                    source_sha256=digest(Path(__file__)))
    scores_path = folder / "scores.json"
    if scores_path.exists():
        stored = read_json(scores_path)
        assert stored["manifest"] == manifest
        return stored["scores"]
    ids = [f'd{depth}-{arm}:{s["row"]}' for s in source]
    caps = [min(len(source), budget // spec["decode_flops"]) for budget in plan["inference_budgets"]]
    if historical:
        fit_path = BASELINE / "weighted_greedy.json"
        assert manifest["training_sha256"] == plan["baseline_d8_sha256"]
        assert digest(fit_path) == plan["baseline_d8_fit_sha256"]
        fit = read_json(fit_path)
        assert fit["manifest"]["training_sha256"] == manifest["training_sha256"] and fit["manifest"]["solver"] == SOLVER
        path = fit["path"]
    else:
        arrays = [np.memmap(s["calib"]["path"], dtype=np.float32, mode="r") for s in source]
        fits = ProgressFits(np.stack(arrays), ids, folder / "fits")
        path, _ = greedy(fits, max(caps))
        del fits
    assert len(path) >= max(caps)
    scores, audits = [], {}
    for inference, cap in zip(plan["inference_budgets"], caps, strict=True):
        lowest = min(item["loss"] for item in path[:cap])
        chosen = next(item for item in path[:cap] if item["loss"] <= lowest + 1e-6)
        assert chosen["gap"] <= SOLVER["gap_tol"]
        subset, weights = zip(*((i, w) for i, w in zip(chosen["subset"], chosen["weights"], strict=True) if w > 0),
                              strict=True)
        assert len(subset) * spec["decode_flops"] <= inference
        key = subset, weights
        if key not in audits:
            audits[key] = {split: mixture_audit(source, subset, weights, split) for split in ("calib", "val")}
        audit = audits[key]
        assert abs(audit["calib"]["nll"] - chosen["loss"]) < 1e-9
        scores.append(dict(depth=depth, N=spec["N"], arm=arm, train_flops=spec["actual_train_flops"],
                           prefix_epochs=spec["prefix_epochs"], inference_budget=inference,
                           inference_flops=len(subset) * spec["decode_flops"], kmax=cap, k=len(subset),
                           candidates=len(source), unavailable_calibration=missing,
                           validation_nll=audit["val"]["nll"], calibration_nll=audit["calib"]["nll"],
                           members=[dict(epoch=source[i]["epoch"], weight=w)
                                    for i, w in zip(subset, weights, strict=True)], audit=audit))
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(scores_path, dict(manifest=manifest, scores=scores))
    print("COMPLETE_SCORE", depth, arm, len(source), len(scores), flush=True)
    return scores


def report():
    import matplotlib
    import numpy as np

    from cycle_start_transfer_score import compare

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(PLAN)
    rows, compact = [], []
    for depth in DEPTHS:
        base, trial = [read_json(OUT / f"d{depth}" / arm / "scores.json")["scores"] for arm in ("half", "winner")]
        assert [row["inference_budget"] for row in base] == plan["inference_budgets"]
        counts = np.array(base[0]["audit"]["val"]["block_counts"])
        draws = np.random.default_rng(0).integers(0, len(counts), size=(2000, len(counts)))
        for b, t in zip(base, trial, strict=True):
            assert b["inference_budget"] == t["inference_budget"] and b["train_flops"] == t["train_flops"]
            rows.append(dict(depth=depth, N=b["N"], training_flops=b["train_flops"],
                             inference_budget=b["inference_budget"], half_k=b["k"], winner_k=t["k"],
                             half_candidates=b["candidates"], winner_candidates=t["candidates"],
                             half_inference_flops=b["inference_flops"], winner_inference_flops=t["inference_flops"],
                             half_validation_nll=b["validation_nll"], winner_validation_nll=t["validation_nll"],
                             winner_missing_calibration=t["unavailable_calibration"], **compare(t, b, draws, counts)))
        compact.extend({k: v for k, v in row.items() if k not in ("audit", "members")} for row in base + trial)
    write_csv(OUT / "comparison.csv", rows)
    write_csv(OUT / "scores.csv", compact)
    atomic_json(OUT / "summary.json", dict(comparisons=rows, chosen_prefixes=[winner(d, plan) for d in DEPTHS],
                bootstrap="Paired validation blocks, conditional on this seed and the selected configurations."))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, layout="constrained")
    for ax, depth in zip(axes, DEPTHS, strict=True):
        selected = [row for row in rows if row["depth"] == depth]
        x = [row["inference_budget"] / 1e9 for row in selected]
        ax.axhline(0, color="#778795", lw=1)
        ax.fill_between(x, [r["ci95_low"] for r in selected], [r["ci95_high"] for r in selected],
                        color="#315a7d", alpha=.16)
        ax.plot(x, [r["validation_delta"] for r in selected], color="#315a7d", marker="o")
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, labels=[f"{value:g}" for value in x])
        ax.set(title=f"d{depth}", xlabel="Inference budget (GFLOPs/token)")
    axes[0].set_ylabel("Validation NLL change from half-cycle recipe")
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)
    print("COMPLETE_REPORT", len(rows), "paired comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    t = commands.add_parser("train")
    t.add_argument("depth", type=int, choices=DEPTHS)
    t.add_argument("arm", choices=ARMS)
    s = commands.add_parser("score")
    s.add_argument("depth", type=int, choices=DEPTHS)
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "plan":
        freeze_plan()
    elif args.command == "train":
        train(args.depth, args.arm)
    elif args.command == "score":
        plan = read_json(PLAN)
        for arm in ARMS:
            fit_arm(args.depth, arm, plan)
    else:
        report()
