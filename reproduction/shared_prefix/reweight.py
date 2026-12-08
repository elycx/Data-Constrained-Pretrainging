"""Reweight training sequences and compare corresponding snapshot pools on U20M."""
import argparse
from bisect import bisect_left
import csv
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from plan import DEPTH, E, OUT, ROOT, U, baseline_run, plan, recipe_schedule

OUTPUT = OUT / "reweighting"
WEIGHT_SEED = 20261121


def assignments(groups=1):
    rng = np.random.default_rng(WEIGHT_SEED)
    return rng.integers(0, 2, size=(groups, E), dtype=np.int8).astype(bool)


def batch_weights(fraction, seed, half, ends, high):
    import torch

    if fraction == 100:
        table = np.where(assignments(len(ends)), 1.1, 0.9)
    else:
        signs = assignments()
        table = np.where(signs if seed == 0 else ~signs, high, 0.8)
    table = table.astype(np.float32)

    def weights(ids, end):
        if fraction == 100 and end <= half:
            return None
        group = bisect_left(ends, end) if fraction == 100 else 0
        return torch.from_numpy(table[group, ids]).to("cuda")

    return weights


def specification(fraction):
    if fraction != 100:
        return plan(fraction)
    row, _ = baseline_run(100, 0)
    return dict(fraction=100, prefix_rows=0, prefix_epochs=0,
                recipe_rows=row["sequence_rows"], recipe_epochs=row["R"],
                N=row["N"])


def train(fraction, high, seconds):
    import signal
    import torch

    from cim_common import DATA, atomic_json, digest
    import train as trainer

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    folder = OUTPUT / f"p{fraction:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data_manifest = json.loads((DATA.parent / "data_manifest.json").read_text())
        for split, meta in data_manifest.items():
            path = DATA / f"{split}.bin"
            assert path.stat().st_size == meta["tokens"] * 2 and digest(path) == meta["sha256"]
        spec = specification(fraction)
        reference = OUT / "p10/prefix/state.pt" if fraction == 10 else None
        if reference is not None:
            assert reference.is_file()
        sources = [Path(__file__), Path(trainer.__file__), Path(__file__).with_name("plan.py"),
                   Path(trainer.upstream.__code__.co_filename), ROOT / "upstream/train.py"]
        identity = dict(spec=spec, weighting="cycle-wise" if fraction == 100 else "complementary",
                        training_weights=[0.9, 1.1] if fraction == 100 else [0.8, high],
                        weight_seed=WEIGHT_SEED, unit="training sequence ID",
                        denominator="unweighted valid target-token count per optimizer update",
                        reference=str(reference) if reference else None,
                        reference_sha256=digest(reference) if reference else None,
                        data=data_manifest, code={str(p.relative_to(ROOT)): digest(p) for p in sources})
        manifest = folder / "identity.json"
        if manifest.exists():
            assert json.loads(manifest.read_text()) == identity, "Config/source mismatch; refuse resume"
        else:
            atomic_json(manifest, identity)
        signal.signal(signal.SIGTERM, trainer.stop)
        half, ends, _ = recipe_schedule(spec)
        deadline = time.monotonic() + seconds
        for seed in ((0,) if fraction == 100 else (0, 1)):
            trainer.stage(spec, f"branch{seed}", seed, reference, deadline, run_root=folder,
                          batch_weights=batch_weights(fraction, seed, half, ends, high))


def controls(fraction):
    from rescore_matched import RESULTS, stratified
    from score import catalog

    all_rows = catalog(fraction)
    if fraction == 10:
        folder = OUT / "p10"
        chosen = json.loads((folder / "matched_candidates.json").read_text())
    else:
        folder = RESULTS / f"U{U}/d{DEPTH}/p{fraction:02d}"
        chosen = None
    scores = json.loads((folder / "matched/scores.json").read_text())
    if chosen is None:
        chosen = stratified(all_rows, scores[0]["pool"])
    assert all(row["pool"] == len(chosen) for row in scores)
    return all_rows, chosen, scores


def score(fraction):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cim_common import atomic_json
    from rescore_matched import evaluate

    folder = OUTPUT / f"p{fraction:02d}"
    original, chosen, old_scores = controls(fraction)
    replacements = {}
    for seed in ((0,) if fraction == 100 else (0, 1)):
        path = folder / f"branch{seed}/complete.json"
        weighted = json.loads(path.read_text())["snapshots"]
        if fraction == 10:
            source = f"branch{seed}"
        else:
            source = baseline_run(fraction, seed)[1].parent.name
        previous = {r["row"]: r for r in original if r["id"].split(":")[0] == source}
        assert [r["row"] for r in weighted] == list(previous), "Snapshot schedules differ"
        for r in weighted:
            base = previous[r["row"]]
            assert r["update"] == base["update"] and r["epoch"] == base["epoch"]
            for split in ("calib", "val"):
                assert r[split]["tokens"] == base[split]["tokens"]
                assert Path(r[split]["path"]).stat().st_size == r[split]["tokens"] * 4
            replacements[base["id"]] = dict(r, id=base["id"])
    assert all(r["id"] in replacements or
               (fraction == 10 and r["id"].startswith("prefix:")) for r in chosen)
    matched = [replacements.get(r["id"], r) for r in chosen]
    atomic_json(folder / "matched_candidates.json", matched)
    new_scores = evaluate(matched, folder / "matched",
                          dict(U=U, depth=DEPTH, prefix=fraction, comparison="reweighting",
                               variant="cycle-wise" if fraction == 100 else "complementary"))

    assert [r["k_cap"] for r in old_scores] == [r["k_cap"] for r in new_scores]
    rows = []
    for old, new in zip(old_scores, new_scores):
        rows.append(dict(k_cap=old["k_cap"], control_k=old["k"], weighted_k=new["k"],
                         control_calibration_nll=old["calibration_nll"],
                         weighted_calibration_nll=new["calibration_nll"],
                         control_validation_nll=old["validation_nll"],
                         weighted_validation_nll=new["validation_nll"],
                         validation_delta=new["validation_nll"] - old["validation_nll"]))
    with (folder / "comparison.csv").open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    caps = [str(r["k_cap"]) for r in rows]
    left.plot(caps, [r["control_validation_nll"] for r in rows], "o-", label="Unweighted")
    left.plot(caps, [r["weighted_validation_nll"] for r in rows], "o-", label="Reweighted")
    left.set_ylabel("Validation NLL (nats)")
    left.legend(frameon=False)
    right.plot(caps, [r["validation_delta"] for r in rows], "o-", color="#00847e")
    right.axhline(0, color=".5", linestyle="--")
    right.set_ylabel("Reweighted minus control (nats)")
    for ax in (left, right):
        ax.set_xlabel("Snapshot cap k")
        ax.grid(axis="y", color="#e5e9ef")
    title = "Cycle-wise reweighting · M=1" if fraction == 100 else f"Complementary reweighting · {fraction}% shared"
    fig.suptitle(f"U20M · N64.8M · C=8e17\n{title}")
    fig.savefig(folder / "comparison.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    parser.add_argument("fraction", choices=(0, 10, 100), type=int)
    parser.add_argument("--high", choices=(1.1, 1.2), type=float)
    parser.add_argument("--seconds", type=int, default=13500)
    args = parser.parse_args()
    assert (U, DEPTH) == (20_000_000, 9)
    if args.stage == "train":
        if args.fraction != 100 and args.high is None:
            parser.error("--high is required for complementary reweighting")
        train(args.fraction, args.high, args.seconds)
    else:
        score(args.fraction)
