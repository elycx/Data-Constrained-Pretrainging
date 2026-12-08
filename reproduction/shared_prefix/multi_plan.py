"""Compute-matched shared-prefix plans for M=2/3 near N=81M."""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproduction/cim_high"))
from cim_common import DATA, E, L, ROOT, U, atomic_json, schedule, targets_at

OUT = ROOT / "reproduction/outputs/u20_shared_prefix_multi_c3e18"
C = 3_000_000_000_000_000_000
DEPTHS = (9, 10, 11)
WIDTH = 640
HEADS = 10
PREFIXES = (20, 40, 60)
MEMBERS = (2, 3)
INFERENCE = 4_800_000_000
VOCAB = 50257
PADDED_VOCAB = math.ceil(VOCAB / 128) * 128


def architecture(depth, width):
    n = 12 * depth * width**2 + PADDED_VOCAB * width
    gates = sum(i % 2 == (depth - 1) % 2 for i in range(depth)) * 32 * HEADS
    context = [L if i % 4 == 3 or i == depth - 1 else L // 2 + 1 for i in range(depth)]
    edges = sum(w * L - w * (w - 1) // 2 for w in context)
    train_per_position = 6 * (n + gates) + 12 * width * edges // L
    decode_per_token = 2 * (n + gates) + 4 * width * sum(context) + 3 * VOCAB
    return dict(depth=depth, heads=HEADS, width=width, N=n, gates=gates,
                train_flops_per_position=train_per_position,
                decode_flops_per_token=decode_per_token)


def plan(depth, members, prefix_percent):
    arch = architecture(depth, WIDTH)
    row_cost = arch["train_flops_per_position"] * L
    total_rows = C // row_cost
    prefix_rows = round(total_rows * prefix_percent / 100 / E) * E
    recipe_rows = (total_rows + (members - 1) * prefix_rows) // members
    executed_rows = members * recipe_rows - (members - 1) * prefix_rows
    actual_flops = executed_rows * row_cost
    spec = dict(**arch, U=U, C=C, M=members, prefix_percent=prefix_percent,
                prefix_rows=prefix_rows, prefix_epochs=prefix_rows // E,
                recipe_rows=recipe_rows, recipe_epochs=targets_at(recipe_rows) / U,
                branch_rows=recipe_rows - prefix_rows,
                branch_epochs=(targets_at(recipe_rows) - targets_at(prefix_rows)) / U,
                total_rows=total_rows, executed_rows=executed_rows,
                actual_flops=actual_flops, unused_flops=C - actual_flops,
                prefix_compute_fraction=(members - 1) * prefix_rows / executed_rows,
                inference_budget=INFERENCE,
                k_cap=min(INFERENCE // arch["decode_flops_per_token"], 10000),
                run_id=f"d{depth}_w{WIDTH}_m{members}_p{prefix_percent}")
    assert WIDTH % HEADS == 0 and (WIDTH // HEADS) % 8 == 0
    assert prefix_rows % E == 0 and prefix_rows < recipe_rows
    assert actual_flops <= C and C - actual_flops < members * row_cost
    return spec


def tasks():
    return [plan(d, m, p) for d in DEPTHS for m in MEMBERS for p in PREFIXES]


def main():
    data_manifest = DATA.parent / "data_manifest.json"
    assert (DATA / "train.bin").is_file() and (DATA / "calib.bin").is_file() and (DATA / "val.bin").is_file()
    manifest = json.loads(data_manifest.read_text())
    assert manifest["train"]["tokens"] >= U
    specs = tasks()
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "plan.json", dict(U=U, C=C, depths=DEPTHS, width=WIDTH, heads=HEADS,
                                        prefixes=PREFIXES, members=MEMBERS,
                                        inference=INFERENCE, data_manifest=str(data_manifest),
                                        data=manifest, tasks=specs))
    for spec in specs:
        print(spec["run_id"], f"N={spec['N']/1e6:.3f}M",
              f"prefix={spec['prefix_epochs']} epochs", f"R={spec['recipe_epochs']:.2f}",
              f"branch={spec['branch_epochs']:.0f} epochs", f"Kcap={spec['k_cap']}",
              f"actual_C={spec['actual_flops']:.6g}")
    print(f"PLAN_COMPLETE {len(specs)} configs, training tokens SHA={manifest['train']['sha256']}")


if __name__ == "__main__":
    main()
