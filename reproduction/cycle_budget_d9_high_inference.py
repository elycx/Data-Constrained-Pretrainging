"""Continue the archived C=2e18 snapshot ensembles up to every pool's full capacity."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from cim_common import atomic_json, digest
from cycle_budget_d9_balanced_proxy import PLAN as BALANCED_PLAN, candidates_from_plan
from cycle_budget_d9_m import OUT as EXPERIMENT, PLAN, read_json, write_csv
from cycle_budget_d9_shared_proxy import PLAN as PROXY_PLAN

OUT = EXPERIMENT / "high_inference"
PREVIOUS = {
    "m1": EXPERIMENT / "weighted_greedy/m1",
    "m2": EXPERIMENT / "weighted_greedy/m2",
    "asymmetric": PROXY_PLAN.parent,
    "balanced": BALANCED_PLAN.parent,
}
NAMES = {"m1": "M=1", "m2": "M=2 independent", "asymmetric": "Proxy 113+51", "balanced": "Proxy 82+82"}
DECODE = 158_092_851
FIRST = 4_800_000_000
TOL = 1e-7


def catalog(arm):
    prior = PREVIOUS[arm]
    path = read_json(prior / "greedy_path.json")
    source_plan = read_json(PLAN)
    baseline = read_json(prior / "scores.json")["scores"][-1]
    assert baseline["inference_budget"] == FIRST
    sources = [PLAN, prior/"greedy_path.json", prior/"scores.json"]
    if arm == "balanced":
        spec = read_json(BALANCED_PLAN)
        assert digest(BALANCED_PLAN) == path["manifest"]["plan_sha256"]
        assert digest(prior/"short_extended/complete.json") == path["manifest"]["short_sha256"]
        sources.extend([BALANCED_PLAN, Path(spec["long"]["path"]), prior/"short_extended/complete.json"])
        entries = candidates_from_plan(spec)
        assert spec["decode_flops"] == DECODE and spec["train_flops"] == baseline["train_flops"]
    else:
        if arm == "asymmetric":
            spec = read_json(PROXY_PLAN)
            assert digest(PROXY_PLAN) == path["manifest"]["plan_sha256"]
            assert digest(PLAN) == spec["training_plan_sha256"]
            assert spec["decode_flops"] == DECODE and spec["virtual_train_flops"] == baseline["train_flops"]
            recipes = [case["trajectories"][0] for case in source_plan["cases"]]
            limits = [branch["cutoff_row"] for branch in spec["branches"]]
            hashes = [branch["manifest_sha256"] for branch in spec["branches"]]
            sources.append(PROXY_PLAN)
        else:
            assert digest(PLAN) == path["manifest"]["plan_sha256"]
            recipes = source_plan["cases"][int(arm[-1])-1]["trajectories"]
            limits = [r["spec"]["cycle_ends"][-1] for r in recipes]
            hashes = path["manifest"]["training_sha256"]
            assert sum(r["spec"]["actual_train_flops"] for r in recipes) == baseline["train_flops"]
        entries = []
        for recipe, limit, sha in zip(recipes, limits, hashes, strict=True):
            label, spec = recipe["label"], recipe["spec"]
            file = Path(recipe.get("archived_manifest", EXPERIMENT/label/"complete.json"))
            assert digest(file) == sha and spec["decode_flops"] == DECODE
            sources.append(file)
            training = read_json(file)
            assert training["identity"]["spec"] == spec and training["identity"]["data"] == source_plan["data"]
            entries.extend(dict(s, id=f"{label}:c{i}") for i, s in enumerate(training["snapshots"], 1)
                           if s["row"] <= limit)
    assert len(entries) == baseline["candidates"]
    chain = path["path"]
    assert len(chain) == FIRST//DECODE
    for fit in chain:
        assert fit["ids"] == [entries[i]["id"] for i in fit["subset"]]
    manifest = dict(arm=arm, decode_flops=DECODE, train_flops=baseline["train_flops"],
                    candidates=len(entries), gap_tolerance=TOL,
                    source_sha256={str(f): digest(f) for f in [*sources, Path(__file__)]},
                    selection="Archive exact greedy through k=30, continue by calibration directional greedy with "
                              "joint simplex refit. Stop early only at full-pool calibration KKT convergence.")
    return entries, chain, baseline, manifest


def calibration(entries):
    count = entries[0]["calib"]["tokens"]
    p = np.empty((len(entries), count), dtype=np.float64)
    for target, s in zip(p, entries, strict=True):
        meta = s["calib"]
        raw = Path(meta["path"]).read_bytes()
        assert len(raw) == count*4 and hashlib.sha256(raw).hexdigest() == meta["sha256"]
        np.exp(np.frombuffer(raw, dtype=np.float32), out=target, dtype=np.float64)
    return p


def joint_fit(chosen, sample, weights, mixture):
    """Use sampled curvature to propose Newton steps and certify on all calibration tokens."""
    count = mixture.size
    loss = float(-np.log(mixture).mean())
    for iteration in range(40):
        gradient = -(chosen @ np.reciprocal(mixture)) / count
        gap = float(max(0., -gradient.min()-1.))
        if gap <= TOL:
            return weights, mixture, loss, gap
        if iteration < 16:
            ratios = sample / (weights @ sample)
            hessian = ratios @ ratios.T / ratios.shape[1]
        else:
            hessian = np.zeros((len(weights), len(weights)))
            for start in range(0, count, 65_536):
                end = min(start+65_536, count)
                ratios = chosen[:, start:end] / mixture[start:end]
                hessian += (ratios @ ratios.T) / count
        hessian.flat[::len(weights)+1] += 1e-10
        linear = gradient + 1.
        scale = max(.001, float(np.max(np.abs(linear))))

        def objective(d):
            slope = hessian @ d
            return float((linear @ d + .5 * (d @ slope))/scale), (linear+slope)/scale

        step = minimize(objective, np.zeros(len(weights)), jac=True, method="SLSQP",
                        constraints=dict(type="eq", fun=np.sum, jac=lambda d: np.ones(len(d))),
                        bounds=[(-w, 1.-w) for w in weights], options=dict(ftol=1e-16, maxiter=400))
        proposal = np.maximum(weights+step.x, 0.)
        proposal /= proposal.sum()
        delta = proposal-weights
        if gradient @ delta >= 0:
            # A feasible gap supplies a descent direction even if the small QP stalls.
            delta = -weights.copy()
            delta[gradient.argmin()] += 1.
        change = delta @ chosen
        for power in range(32):
            fraction = 2.**-power
            next_mix = mixture + fraction*change
            if next_mix.min() > 0:
                next_loss = float(-np.log(next_mix).mean())
                if next_loss <= loss + 5e-15:
                    weights += fraction*delta
                    mixture, loss = next_mix, next_loss
                    break
        else:
            raise RuntimeError(f"Joint fit could not improve k={len(weights)}, gap={gap}")
    raise RuntimeError(f"Joint fit did not converge at k={len(weights)}, gap={gap}")


def extend(folder, p, initial, manifest):
    progress = folder / "greedy_path.json"
    if progress.exists():
        saved = read_json(progress)
        assert saved["manifest"] == manifest
        if saved.get("full_pool_gap") is not None:
            return saved
        path = saved["path"]
    else:
        path = initial.copy()
    seed = path[-1]
    indices = seed["subset"].copy()
    weights = np.array(seed["weights"], dtype=np.float64)
    chosen = np.empty_like(p)
    chosen[:len(indices)] = p[indices]
    mixture = weights @ chosen[:len(indices)]
    assert abs(-np.log(mixture).mean()-seed["loss"]) < 1e-9
    sample_idx = np.random.default_rng(0).choice(p.shape[1], 32_768, replace=False)
    sample_idx.sort()
    while True:
        directions = (p @ np.reciprocal(mixture)) / mixture.size
        full_pool_gap = float(max(0., directions.max()-1.))
        if full_pool_gap <= TOL or len(indices) == len(p):
            assert full_pool_gap <= TOL+1e-12
            break
        directions[indices] = -np.inf
        index = int(directions.argmax())
        chosen[len(indices)] = p[index]
        indices.append(index)
        k = len(indices)
        weights, mixture, loss, gap = joint_fit(chosen[:k], chosen[:k, sample_idx], np.r_[weights, 0.], mixture)
        assert loss <= path[-1]["loss"]+1e-9
        path.append(dict(subset=indices.copy(), weights=weights.tolist(), loss=loss, gap=gap))
        atomic_json(progress, dict(manifest=manifest, path=path))
        print("FIT", k, round(loss, 10), "gap", f"{gap:.3g}", flush=True)
    saved = dict(manifest=manifest, path=path, full_pool_gap=full_pool_gap)
    atomic_json(progress, saved)
    return saved


def validate(entries, weights):
    tokens = entries[0]["val"]["tokens"]
    buffers = [np.memmap(s["val"]["path"], mode="r", dtype=np.float32) for s in entries]
    hashes = [hashlib.sha256() for _ in entries]
    losses = np.zeros(len(weights))
    assert all(buf.size == tokens for buf in buffers)
    for start in range(0, tokens, 65_536):
        end = min(start+65_536, tokens)
        p = np.empty((len(entries), end-start), dtype=np.float64)
        for buf, row, sha in zip(buffers, p, hashes, strict=True):
            sha.update(buf[start:end])
            np.exp(buf[start:end], out=row, dtype=np.float64)
        log_mixture = weights @ p
        np.log(log_mixture, out=log_mixture)
        losses -= log_mixture.sum(axis=1)
    assert all(s["val"]["sha256"] == sha.hexdigest() for s, sha in zip(entries, hashes, strict=True))
    return losses / tokens


def score(arm):
    folder = OUT / arm
    entries, original, baseline, manifest = catalog(arm)
    destination = folder / "scores.json"
    if destination.exists():
        assert read_json(destination)["manifest"] == manifest
        return
    folder.mkdir(parents=True, exist_ok=True)
    saved = extend(folder, calibration(entries), original, manifest)
    fits = saved["path"]
    caps = range(FIRST//DECODE, len(entries)+1)
    weights = np.zeros((len(caps), len(entries)))
    rows = []
    for i, cap in enumerate(caps):
        chosen = min(fits[:cap], key=lambda fit: fit["loss"])
        weights[i, chosen["subset"]] = chosen["weights"]
        assert np.isclose(weights[i].sum(), 1., atol=1e-10, rtol=0)
        count = int((weights[i] > 0.).sum())
        assert 0 < count <= cap
        rows.append(dict(I=FIRST if i == 0 else cap*DECODE, kmax=cap, k=count, candidates=len(entries),
                         calibration_nll=chosen["loss"], actual_inference_flops=count*DECODE))
    for row, nll in zip(rows, validate(entries, weights), strict=True):
        row["validation_nll"] = float(nll)
    assert abs(rows[0]["validation_nll"]-baseline["validation_nll"]) < 1e-9
    assert abs(rows[0]["calibration_nll"]-baseline["calibration_nll"]) < 1e-9
    atomic_json(destination, dict(manifest=manifest, full_pool_gap=saved["full_pool_gap"],
                                  greedy_steps=len(fits), scores=rows))
    print("COMPLETE_SCORE", arm, rows[-1], flush=True)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {arm: read_json(OUT/arm/"scores.json") for arm in NAMES}
    results = {arm: record["scores"] for arm, record in data.items()}
    budgets = sorted(set(row["I"] for rows in results.values() for row in rows))
    rows = []
    for budget in budgets:
        out = dict(I=budget, I_gflops_per_token=budget/1e9)
        for arm, scores in results.items():
            chosen = scores[min(len(scores)-1, budget//DECODE - FIRST//DECODE)]
            out.update({f"{arm}_{key}": chosen[key] for key in ("validation_nll", "calibration_nll", "k", "kmax")})
        out["best"] = min(NAMES, key=lambda name: out[f"{name}_validation_nll"])
        rows.append(out)
    write_csv(OUT/"comparison.csv", rows)
    figure, (ax, counts) = plt.subplots(2, 1, figsize=(8.4, 7), sharex=True, layout="constrained")
    for arm, label in NAMES.items():
        x = [r["I_gflops_per_token"] for r in rows]
        ax.plot(x, [r[f"{arm}_validation_nll"] for r in rows], label=label)
        counts.plot(x, [r[f"{arm}_k"] for r in rows], label=label)
    ax.set(ylabel="Validation NLL")
    ax.legend(frameon=False)
    counts.set(xlabel="Inference budget (GFLOPs/token)", ylabel="Positive-weight snapshots")
    for panel in (ax, counts):
        for arm in ("m2", "m1"):
            panel.axvline(results[arm][-1]["I"]/1e9, color=".55", linestyle="--", linewidth=1)
        panel.grid(alpha=.2)
    figure.savefig(OUT/"comparison.png", dpi=170)
    atomic_json(OUT/"summary.json", dict(arms={arm: dict(candidates=len(scores)+FIRST//DECODE-1,
                   full_budget=scores[-1]["I"], greedy_steps=data[arm]["greedy_steps"],
                   full_pool_gap=data[arm]["full_pool_gap"], first=scores[0], last=scores[-1],
                   empirical_minimum=min(scores, key=lambda r:r["validation_nll"]))
                   for arm, scores in results.items()}, rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*NAMES, "report", "check"))
    task = parser.parse_args().task
    if task == "report":
        report()
    elif task == "check":
        for arm in NAMES:
            entries, _, _, _ = catalog(arm)
            for s in entries:
                for split in ("calib", "val"):
                    assert Path(s[split]["path"]).stat().st_size == 4*s[split]["tokens"]
            print(arm, len(entries), len(entries)*DECODE)
    else:
        score(task)


if __name__ == "__main__":
    main()
