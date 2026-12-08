"""Resume independent trajectories and score compute-matched prefix endpoints."""

import argparse
import fcntl
import json
import time

from multi_plan import DATA, DEPTHS, OUT, ROOT, atomic_json, plan, tasks
from multi_score import group_folder, score_spec, stage_names


def endpoint_specs():
    independent = [plan(depth, m, 0) for depth in DEPTHS for m in (2, 3)]
    single = []
    for depth in DEPTHS:
        spec = plan(depth, 1, 0)
        spec.update(prefix_percent=100, prefix_rows=spec["recipe_rows"],
                    prefix_epochs=spec["recipe_epochs"], branch_rows=0, branch_epochs=0.0,
                    run_id=f"d{depth}_w{spec['width']}_m1_p100")
        single.append(spec)
    return single + independent


def trajectories():
    return [(spec, name, seed) for spec in endpoint_specs()
            for seed, name in enumerate(stage_names(spec))]


def train(index, seconds):
    import multi_train as trainer

    assert trainer.torch.cuda.is_available() and trainer.torch.cuda.is_bf16_supported()
    spec, name, seed = trajectories()[index]
    folder = group_folder(spec) / name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((DATA.parent / "data_manifest.json").read_text())
        for split in ("train", "calib", "val"):
            path = DATA / f"{split}.bin"
            assert path.stat().st_size == 2 * manifest[split]["tokens"]
            assert trainer.digest(path) == manifest[split]["sha256"]
        hashes = trainer.source_hashes()
        script = ROOT / "reproduction/shared_prefix/multi_endpoints.py"
        hashes[str(script.relative_to(ROOT))] = trainer.digest(script)
        identity = dict(spec=spec, stage=name, seed=seed, data_manifest=manifest,
                        source_sha256=hashes)
        receipt = folder / "identity.json"
        if receipt.exists():
            assert json.loads(receipt.read_text()) == identity, f"Resume identity mismatch: {receipt}"
        else:
            atomic_json(receipt, identity)
        if (folder / "state.pt").is_file():
            print("RESUME_CHECKPOINT", spec["run_id"], name, flush=True)
        trainer.stage(spec, name, seed, None, time.monotonic() + seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "train", "score", "score-interior"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--seconds", type=int, default=32_400)
    args = parser.parse_args()
    if args.phase == "train":
        train(args.index, args.seconds)
    elif args.phase == "score":
        score_spec(endpoint_specs()[args.index])
    elif args.phase == "score-interior":
        score_spec(tasks()[args.index])
    else:
        configs = endpoint_specs()
        stages = [dict(index=i, run_id=spec["run_id"], stage=name, seed=seed)
                  for i, (spec, name, seed) in enumerate(trajectories())]
        atomic_json(OUT / "endpoint_plan.json", dict(configurations=configs, trajectories=stages))
        for row in stages:
            print(row)


if __name__ == "__main__":
    main()
