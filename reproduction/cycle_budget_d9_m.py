"""Compare one or two d9 trajectories at the same total training budget."""
import argparse
from pathlib import Path

from cim_common import DATA, E, ROOT, U, atomic_json, digest, targets_at
from cycle_budget_1e18 import OUT as PREVIOUS
from cycle_budget_followup import batches_for
from cycle_compute_curve import train_cycles
from cycle_start_transfer import BUDGETS, read_json, write_csv

OUT = ROOT / "reproduction/outputs/u20_d9_c2e18_cycle_m_comparison"
PLAN = OUT / "plan.json"
BUDGET = 2 * 10**18
SOURCE = PREVIOUS / "d9-r62-s0/complete.json"


def freeze_plan():
    original = read_json(SOURCE)
    old = original["identity"]["spec"]
    data = read_json(DATA.parent / "data_manifest.json")
    assert data == original["identity"]["data"]
    for split, meta in data.items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == 2 * meta["tokens"] and digest(path) == meta["sha256"]
    assert (old["U"], old["depth"], old["seed"], old["prefix_epochs"]) == (U, 9, 0, 62)
    assert old["prefix_flops"] == 548070967677026304 and old["transfer_epochs"] == 124
    assert old["reference_budget"] == BUDGET // 2 and old["warmup_updates"] == 200
    assert len(original["snapshots"]) == old["complete_cycles"]
    row_flops = old["row_flops"]
    rows = BUDGET // row_flops
    start = old["prefix_rows"]
    ends = [*range(start + E, rows, E), rows]
    batches = batches_for(start, ends)
    extended = dict(old, reference_budget=BUDGET, reference_epochs=targets_at(rows) / U,
                    actual_train_flops=rows * row_flops, cycle_ends=ends,
                    complete_cycles=(rows - start) // E, updates=len(batches))
    assert extended["actual_train_flops"] == 2 * old["actual_train_flops"]
    assert extended["cycle_ends"][:old["complete_cycles"]] == old["cycle_ends"][:old["complete_cycles"]]
    assert old["cycle_ends"][-1] == (BUDGET // 2) // row_flops
    assert batches_for(start, old["cycle_ends"]) != batches[:old["updates"]]
    plan = dict(data=data, training_budget=BUDGET,
                inference_budgets=list(BUDGETS), original_sha256=digest(SOURCE), cases=[
                    dict(M=1, trajectories=[dict(label="m1-s0", spec=extended)]),
                    dict(M=2, trajectories=[
                        dict(label="m2-s0", spec=old, archived_manifest=str(SOURCE)),
                        dict(label="m2-s1", spec=dict(old, seed=1)),
                    ]),
                ])
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(PLAN, plan)
    for case in plan["cases"]:
        for traj in case["trajectories"]:
            s = traj["spec"]
            print(traj["label"], s["actual_train_flops"], s["updates"], s["complete_cycles"],
                  "reuse" if "archived_manifest" in traj else "train")


def train(m):
    from cim_high import cim_train as trainer

    plan = read_json(PLAN)
    case = plan["cases"][m - 1]
    assert case["M"] == m
    item = case["trajectories"][-1]
    spec = item["spec"]
    label = item["label"]
    batches = batches_for(spec["prefix_rows"], spec["cycle_ends"])
    assert len(batches) == spec["updates"]
    train_cycles(spec, batches, OUT / label, plan["data"], label, trainer, spec["reference_epochs"],
                 (Path(__file__), Path(__file__).with_name("cycle_budget_followup.py"), PLAN),
                 calibration=True, score_partial_cycle=False)


def candidates_for(case, plan):
    candidates, manifest_hashes = [], []
    train_flops = 0
    for item in case["trajectories"]:
        source = item.get("archived_manifest")
        path = Path(source) if source else OUT / item["label"] / "complete.json"
        manifest_hash = digest(path)
        if source:
            assert manifest_hash == plan["original_sha256"]
        run = read_json(path)
        spec = item["spec"]
        assert run["identity"]["spec"] == spec and run["identity"]["data"] == plan["data"]
        assert run["updates"] == spec["updates"]
        snapshots = run["snapshots"]
        assert [s["row"] for s in snapshots] == spec["cycle_ends"][:spec["complete_cycles"]]
        for i, snap in enumerate(snapshots):
            for split in ("calib", "val"):
                meta = snap[split]
                file = Path(meta["path"])
                assert file.stat().st_size == 4 * meta["tokens"] and digest(file) == meta["sha256"]
            candidates.append(dict(snap, seed=spec["seed"], age=len(snapshots) - i - 1,
                                   id=f'{item["label"]}:c{i + 1}'))
        train_flops += spec["actual_train_flops"]
        manifest_hashes.append(manifest_hash)
    return candidates, manifest_hashes, train_flops


def score(m):
    import numpy as np

    from cim_fine.cim_select import SOLVER, paper
    from cim_select import mixture_audit
    from cycle_start_transfer_score import ProgressFits

    plan = read_json(PLAN)
    case = plan["cases"][m - 1]
    assert case["M"] == len(case["trajectories"]) == m
    config = case["trajectories"][0]["spec"]
    candidates, training_hashes, train_flops = candidates_for(case, plan)
    assert 0 <= BUDGET - train_flops < config["row_flops"]
    folder = OUT / "scoring" / f"m{m}"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "scores.json"
    manifest = dict(training_sha256=training_hashes, plan_sha256=digest(PLAN),
                    solver=SOLVER, score_sha256=digest(Path(__file__)))
    if output.exists():
        assert read_json(output)["manifest"] == manifest
        print("PRESERVE_SCORE", m, flush=True)
        return
    arrays = [np.memmap(s["calib"]["path"], dtype=np.float32, mode="r") for s in candidates]
    fits = ProgressFits(np.stack(arrays), [s["id"] for s in candidates], folder / "fits")
    ages = [s["age"] for s in candidates]
    caps = {i: min(len(candidates), i // config["decode_flops"]) for i in plan["inference_budgets"]}
    choices = [paper(fits, ages, cap, converged=True) for cap in sorted(set(caps.values()))]
    results, audits = [], {}
    for inference, cap in caps.items():
        choice = min((s for s in choices if sum(w > 0 for w in s["weights"]) <= cap),
                     key=lambda s: s["loss"])
        weighted = [(i, w) for i, w in zip(choice["subset"], choice["weights"], strict=True) if w > 0]
        subset, weights = zip(*weighted, strict=True)
        assert abs(sum(weights) - 1.) < 1e-10 and 0 < len(subset) <= cap
        key = subset, weights
        if key not in audits:
            audits[key] = {split: mixture_audit(candidates, subset, weights, split) for split in ("calib", "val")}
        audit = audits[key]
        assert abs(audit["calib"]["nll"] - choice["loss"]) < 1e-9
        results.append(dict(M=m, inference_budget=inference, actual_inference_flops=len(subset) * config["decode_flops"],
                            k=len(subset), kmax=cap, candidates=len(candidates), train_flops=train_flops,
                            validation_nll=audit["val"]["nll"], calibration_nll=audit["calib"]["nll"],
                            strategy=choice["strategy"], audit=audit,
                            members=[dict(seed=candidates[i]["seed"], epoch=candidates[i]["epoch"], weight=w)
                                     for i, w in weighted]))
        print("SCORE", m, inference, len(subset), audit["val"]["nll"], flush=True)
    atomic_json(output, dict(manifest=manifest, scores=results))


def report():
    import matplotlib
    import numpy as np

    from cycle_start_transfer_score import compare

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(PLAN)
    one, two = [read_json(OUT / "scoring" / f"m{m}/scores.json")["scores"] for m in (1, 2)]
    assert [row["inference_budget"] for row in one] == plan["inference_budgets"]
    counts = np.array(one[0]["audit"]["val"]["block_counts"])
    draws = np.random.default_rng(0).integers(0, len(counts), size=(2000, len(counts)))
    rows = []
    for a, b in zip(one, two, strict=True):
        assert a["train_flops"] == b["train_flops"] and a["inference_budget"] == b["inference_budget"]
        rows.append(dict(inference_budget=a["inference_budget"], train_flops=a["train_flops"],
                         m1_k=a["k"], m2_k=b["k"], m1_candidates=a["candidates"], m2_candidates=b["candidates"],
                         m1_inference_flops=a["actual_inference_flops"], m2_inference_flops=b["actual_inference_flops"],
                         m1_validation_nll=a["validation_nll"], m2_validation_nll=b["validation_nll"],
                         m2_seed0_weight=sum(s["weight"] for s in b["members"] if s["seed"] == 0),
                         m2_seed1_weight=sum(s["weight"] for s in b["members"] if s["seed"] == 1),
                         **compare(b, a, draws, counts)))
    write_csv(OUT / "comparison.csv", rows)
    atomic_json(OUT / "summary.json", dict(comparisons=rows, prefix_flops=548070967677026304,
                bootstrap="Paired validation blocks conditional on the trained seeds and calibration fits."))
    x = [r["inference_budget"] / 1e9 for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    for m, color in ((1, "#185b81"), (2, "#a5472c")):
        ax.plot(x, [r[f"m{m}_validation_nll"] for r in rows], marker="o", color=color, label=f"M={m}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, labels=[f"{v:g}" for v in x])
    ax.set(title="d9 at 2e18 training FLOPs", xlabel="Inference budget (GFLOPs/token)", ylabel="Validation NLL")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)
    print("COMPLETE_REPORT", len(rows), "comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    for name in ("train", "score"):
        commands.add_parser(name).add_argument("m", type=int, choices=(1, 2))
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "plan":
        freeze_plan()
    elif args.command == "train":
        train(args.m)
    elif args.command == "score":
        score(args.m)
    else:
        report()
