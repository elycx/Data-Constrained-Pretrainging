"""Sweep cycle starts at U20M and compare with the paper's fixed-M prescriptions."""
import argparse
import math
from itertools import count
from pathlib import Path

from cim_common import DATA, E, L, ROOT, U, atomic_json, digest, targets_at
from cycle_budget_followup import batches_for
from cycle_compute_curve import training_hparams, train_cycles
from cycle_start_transfer import BUDGETS, read_json, write_csv

OUT = ROOT / "reproduction/outputs/u20_c1e18_cycle_budget_sweep"
PLAN = OUT / "plan.json"
BUDGET = 10**18
DEPTHS = (8, 9, 10)
TARGETS = tuple(number * 10**16 for number in (25, 35, 45, 55, 70))
PAPER = "https://arxiv.org/html/2610.37842v1"


def model(depth):
    width = 64 * depth
    n = 49152 * depth**3 + 3219456 * depth
    gates = math.ceil(depth / 2) * 32 * depth
    keys = [L if layer % 4 == 3 or layer == depth - 1 else L // 2 + 1 for layer in range(depth)]
    pairs = sum(window * L - window * (window - 1) // 2 for window in keys)
    train_per_token = 6 * (n + gates) + 12 * width * pairs // L
    decode = 2 * (n + gates) + 4 * width * sum(keys) + 3 * 50257
    return dict(depth=depth, N=n, row_flops=L * train_per_token, decode_flops=decode)


def paper_loss(n, r, m):
    return (2.18 + 165 / n**.298 + 1759 / (U * r)**.408
            + 117 * (r - 1)**.0791 * (n / U**3.04)**.162
            - 192 / (n**.224 * U**.137 * r**.263) * (1 - 1 / m)**1.12)


def paper_choice(m):
    options = []
    for depth in count(6):
        n = model(depth)["N"]
        r = BUDGET / (6 * U * n * m)
        if r < 1:
            break
        options.append(dict(depth=depth, N=n, paper_epochs=r, predicted_nll=paper_loss(n, r, m)))
    return min(options, key=lambda item: item["predicted_nll"])


def configuration(depth, m, seed, target=None):
    architecture = model(depth)
    row_flops = architecture["row_flops"]
    rows = BUDGET // (m * row_flops)
    prefix = rows // 2 if target is None else round(target / (E * row_flops)) * E
    ends = [*range(prefix + E, rows, E), rows]
    complete_cycles = (rows - prefix) // E
    total_epochs = targets_at(rows) / U
    prefix_epochs = targets_at(prefix) / U
    transfer_epochs = total_epochs if target is None else 2 * prefix_epochs
    batches = batches_for(prefix, ends)
    virtual_updates = len(batches) if target is None else 2 * math.ceil(prefix / 240)
    assert complete_cycles >= 2 and 0 <= BUDGET - m * rows * row_flops < m * row_flops
    return dict(**architecture, U=U, M=m, seed=seed, target_prefix_flops=target,
                prefix_rows=prefix, prefix_flops=prefix * row_flops, prefix_epochs=prefix_epochs,
                transfer_epochs=transfer_epochs, reference_epochs=total_epochs, reference_budget=BUDGET,
                actual_train_flops=rows * row_flops, cycle_ends=ends, complete_cycles=complete_cycles,
                updates=len(batches), warmup_updates=max(1, min(200, virtual_updates // 10)),
                **training_hparams(architecture["N"], transfer_epochs))


def freeze_plan():
    data = read_json(DATA.parent / "data_manifest.json")
    for split, meta in data.items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == 2 * meta["tokens"] and digest(path) == meta["sha256"]
    cases = []
    for depth in DEPTHS:
        for target in TARGETS:
            case = configuration(depth, 1, 0, target)
            cases.append(dict(case=f'd{depth}-r{case["prefix_epochs"]:g}', trajectories=[case]))
    for m in (1, 2):
        selected = paper_choice(m)
        trajectories = [configuration(selected["depth"], m, seed) for seed in range(m)]
        cases.append(dict(case=f"paper-m{m}", prescription=selected, trajectories=trajectories))
    plan = dict(cases=cases, data=data, inference_budgets=list(BUDGETS), paper=PAPER,
                compute="Use nominal 6*U*N*R*M for paper model selection and the same "
                        "attention-aware actual FLOP cap for every measured run.",
                snapshots="Score complete one-epoch cycles only. Spend the remaining rows at the "
                          "unchanged one-epoch LR/WD slope.",
                ensemble="Apply the paper's Appendix B.5 selection to all runs on calibration. "
                         "Choose each depth's C' and the overall C' winner on calibration.")
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(PLAN, plan)
    rows = []
    for case in cases:
        first = case["trajectories"][0]
        rows.append({key: first[key] for key in ("depth", "N", "M", "target_prefix_flops",
                     "prefix_flops", "prefix_epochs", "reference_epochs", "transfer_epochs",
                     "actual_train_flops", "updates", "warmup_updates", "complete_cycles")}
                    | {"case": case["case"], "paper_prediction": case.get("prescription", {}).get("predicted_nll")})
    write_csv(OUT / "planned_grid.csv", rows)
    for row in rows:
        print(row["case"], row["prefix_flops"], row["updates"], row["complete_cycles"])


def train(index):
    plan = read_json(PLAN)
    runs = [(case["case"], spec) for case in plan["cases"] for spec in case["trajectories"]]
    label, spec = runs[index]
    if spec["depth"] == 8:
        import cim_train as trainer
    else:
        from cim_high import cim_train as trainer
    batches = batches_for(spec["prefix_rows"], spec["cycle_ends"])
    assert len(batches) == spec["updates"]
    label = f'{label}-s{spec["seed"]}'
    folder = OUT / label
    train_cycles(spec, batches, folder, plan["data"], label, trainer, spec["reference_epochs"],
                 (Path(__file__), Path(__file__).with_name("cycle_budget_followup.py"), PLAN),
                 calibration=True, score_partial_cycle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("train").add_argument("index", type=int, choices=range(18))
    args = parser.parse_args()
    if args.command == "plan":
        freeze_plan()
    else:
        train(args.index)
