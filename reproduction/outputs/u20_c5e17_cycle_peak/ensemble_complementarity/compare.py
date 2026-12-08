"""Measure true-token probability complementarity for the one- and two-epoch schedules."""
import json
from math import log
from pathlib import Path

import numpy as np

DEST = Path(__file__).resolve().parent
ROOT = DEST.parent
ORIGINAL = "original"
RAMP = "plateau_decay_2epoch"
FIXED = "plateau_decay_2epoch_wd1"
PHASES = (ORIGINAL, RAMP, FIXED)


def read_json(path):
    return json.loads(path.read_text())


def pair_gap(a, b):
    # Average the two per-token probabilities before taking a negative log.
    # Jensen gap equals mean(log(cosh((logp_a - logp_b) / 2))).
    def cache(s):
        info = s["val"]
        file = Path(info["path"])
        assert file.stat().st_size == 4 * info["tokens"]
        return np.memmap(file, dtype=np.float32, mode="r")
    left, right = cache(a), cache(b)
    assert len(left) == len(right)
    total = 0.
    for offset in range(0, len(left), 262144):
        half_diff = .5 * (left[offset:offset+262144].astype(np.float64) - right[offset:offset+262144])
        total += (np.logaddexp(half_diff, -half_diff) - log(2)).sum()
    jensen_gap = total / len(left)
    l_a, l_b = a["val"]["nll"], b["val"]["nll"]
    return dict(epoch_a=a["epoch"], epoch_b=b["epoch"], jensen_gap=float(jensen_gap),
                gain_over_better_member=float(jensen_gap - .5*abs(l_a - l_b)))


def decomposition():
    reference = read_json(ROOT/FIXED/"comparison.json")["ensemble_scores"]
    out = {}
    for pool, arms in reference.items():
        out[pool] = {}
        for phase in PHASES:
            if pool == "all_epoch_ends":
                folder = ROOT/phase
                snaps = read_json(folder/"complete.json")["snapshots"]
                fits = read_json(folder/"weighted_greedy.json")["path"]
            else:
                parent = FIXED if phase == FIXED else RAMP
                data = read_json(ROOT/parent/"matched"/phase/"complete.json")
                snaps, fits = data["candidates"], data["path"]
            scores = arms[phase]
            assert len(fits) == len(scores)
            best_single = scores[0]["validation_nll"]
            summaries = []
            for k in (2, 8, len(fits)):
                fit, score = fits[k-1], scores[k-1]
                weights = fit["weights"]
                assert len(weights) == k and abs(sum(weights)-1.) < 1e-12
                mix = score["validation_nll"]
                average_member = sum(w*snaps[i]["val"]["nll"] for w,i in zip(weights,fit["subset"],strict=True))
                summaries.append(dict(k=k, selected_single_nll=best_single,
                                      weighted_individual_nll=average_member, mixture_nll=mix,
                                      mixture_gain=best_single-mix, jensen_gap=average_member-mix,
                                      individual_quality_gap=average_member-best_single,
                                      equivalent_equal_weights_k=1./sum(w*w for w in weights)))
            out[pool][phase] = summaries
    return out


def main():
    arms = {p: read_json(ROOT/p/"complete.json")["snapshots"] for p in PHASES}
    assert len({tuple(x["row"] for x in rows) for rows in arms.values()}) == 1
    assert all(len(x) == 37 for x in arms.values())
    full_epochs = {p: x[:-1] for p,x in arms.items()}
    by_spacing = {}
    for phase, snaps in full_epochs.items():
        ends = snaps[1::2]
        assert len(ends) == 18
        by_spacing[f"{phase}_aligned_two_epoch"] = [pair_gap(a,b) for a,b in zip(ends,ends[1:])]
        if phase == ORIGINAL:
            by_spacing["original_adjacent_one_epoch"] = [pair_gap(a,b) for a,b in zip(snaps,snaps[1:])]
        else:
            by_spacing[f"{phase}_plateau_to_decay"] = [pair_gap(a,b) for a,b in zip(snaps[::2],ends,strict=True)]
    summary = {}
    for name, pairs in by_spacing.items():
        summary[name] = dict(count=len(pairs), mean_jensen_gap=float(np.mean([p["jensen_gap"] for p in pairs])),
                             mean_gain_over_better_member=float(np.mean([p["gain_over_better_member"] for p in pairs])))
        print(name, summary[name], flush=True)
    result = dict(decomposition=decomposition(), pair_summary=summary, pairs=by_spacing)
    temp = DEST/"diagnostics.json.tmp"
    temp.write_text(json.dumps(result, indent=2)+"\n")
    temp.replace(DEST/"diagnostics.json")


if __name__ == "__main__":
    main()
