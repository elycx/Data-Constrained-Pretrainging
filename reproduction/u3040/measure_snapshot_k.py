"""Evaluate every saved greedy step on held-out token probabilities."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "reproduction/outputs"
OUT = OUTPUTS / "u3040_law/report"
CONFIGS = {
    "Dataset size U": [(u, 8, 2, 9) for u in (20, 30, 40)],
    "Training compute C": [(30, c, 1, 9) for c in (2, 4, 8, 16)],
    "Model size N": [(30, 8, 1, d) for d in (9, 11)],
    "Trajectory count M": [(30, 8, m, 9) for m in (1, 2, 3)],
}


def saved_path(u, c, m, depth):
    folder = f"C{c*10**17}_M{m}_d{depth}"
    if u == 20:
        base = OUTPUTS / "u20_cim_high/selection_extra_i"
    else:
        base = OUTPUTS / f"u3040_law/U{u*10**6}/selection"
    return base / folder / "matched_greedy_path.json"


def heldout_losses(candidates, steps):
    used = sorted({j for step in steps for j, w in zip(step["subset"], step["weights"]) if w > 0})
    index = {j: col for col, j in enumerate(used)}
    weights = np.zeros((len(steps), len(used)))
    for row, step in enumerate(steps):
        for j, weight in zip(step["subset"], step["weights"]):
            if weight > 0:
                weights[row, index[j]] = weight
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-10, rtol=0)
    arrays = [np.memmap(candidates[j]["val"]["path"], mode="r", dtype=np.float32) for j in used]
    tokens = len(arrays[0])
    assert all(len(a) == tokens for a in arrays)
    totals = np.zeros(len(steps))
    for start in range(0, tokens, 65536):
        logp = np.array([a[start:start+65536] for a in arrays], dtype=np.float64)
        shift = logp.max(axis=0)
        probabilities = weights @ np.exp(logp - shift)
        assert np.all(probabilities > 0)
        totals -= (np.log(probabilities) + shift).sum(axis=1)
    return totals / tokens, (weights > 0).sum(axis=1)


def measure(config, models, planned, reference):
    u, c, m, depth = config
    source = saved_path(*config)
    data = json.loads(source.read_text())
    steps, candidates = data["path"], data["candidates"]
    losses, active_counts = heldout_losses(candidates, steps)
    n = models[depth]
    if u == 20:
        prior = reference[(u, c, m, n)]
        r = float(prior[0]["R"])
    else:
        r = planned[u, c, m, depth]
    result = []
    for requested, (step, value, k) in enumerate(zip(steps, losses, active_counts), 1):
        for prior in reference[(u, c, m, n)]:
            if int(prior["k"]) == k and abs(float(prior["calibration_nll"]) - step["loss"]) < 1e-10:
                np.testing.assert_allclose(value, float(prior["validation_nll"]), atol=1e-9, rtol=0)
        result.append(dict(U=u*10**6, C=c*10**17, N=n, M=m, R=r, n_pool=len(candidates),
                           requested_k=requested, k=int(k), calibration_nll=step["loss"],
                           validation_nll=float(value), gain_vs_k1=float(losses[0]-value),
                           path=str(source.relative_to(ROOT))))
    print(f"MEASURED {u=} {c=} {n=} {m=} points={len(result)}", flush=True)
    return result


def figures(curves):
    colors = ("#007e79", "#9465A2", "#D07530", "#4F72A3")
    for field, title, ylabel, file in [
        ("validation_nll", "Held-out loss vs. snapshot count", "Validation NLL (nats)", "snapshot_k_validation"),
        ("gain_vs_k1", "Averaging gain vs. snapshot count", "Validation NLL gain vs. k=1 (nats)", "snapshot_k_gain"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
        fig.suptitle(title, fontsize=19, fontweight="bold", color="#163148")
        for ax, (panel, configs) in zip(axes.flat, CONFIGS.items()):
            for config, color in zip(configs, colors):
                rows = curves[config]
                first = rows[0]
                label = dict(zip(CONFIGS, (
                    f"U={first['U']/1e6:g}M", f"C={first['C']:.1e}",
                    f"N={first['N']/1e6:.1f}M", f"M={first['M']}",
                )))[panel]
                ax.plot([r["requested_k"] for r in rows], [r[field] for r in rows],
                        "o-", ms=2.8, lw=1.5, color=color, label=label)
            u, c, _, _ = configs[0]
            n = curves[configs[0]][0]["N"]/1e6
            m = configs[0][2]
            fixed = {
                "Dataset size U": f"C={c}e17, N={n:.1f}M, M={m}",
                "Training compute C": f"U={u}M, N={n:.1f}M, M={m}",
                "Model size N": f"U={u}M, C={c}e17, M={m}",
                "Trajectory count M": f"U={u}M, C={c}e17, N={n:.1f}M",
            }[panel]
            ax.set(title=f"{panel}  |  {fixed}", xlabel="Snapshot budget k along saved greedy path", ylabel=ylabel)
            ax.legend(frameon=False, fontsize=8)
            ax.grid(axis="y", color="#e3e8ec")
            ax.spines[["top", "right"]].set_visible(False)
        fig.supxlabel("Weights fitted on calibration. Each line ends at the last stored step.",
                      fontsize=9, color="#536477")
        fig.savefig(OUT / f"{file}.png", dpi=175)
        yield fig


def main():
    with (ROOT / "reproduction/plans/u3040_law/models.csv").open() as f:
        models = {int(r["depth"]): int(r["N_paper"]) for r in csv.DictReader(f)}
    with (ROOT / "reproduction/plans/u3040_law/groups.csv").open() as f:
        planned = {(int(r["U"])//10**6, int(r["C"])//10**17, int(r["M"]), int(r["depth"])):
                   float(r["R_actual"]) for r in csv.DictReader(f)}
    reference = {}
    with (OUT / "validation_points.csv").open() as f:
        for row in csv.DictReader(f):
            key = int(row["U"])//10**6, int(row["C"])//10**17, int(row["M"]), int(row["N"])
            reference.setdefault(key, []).append(row)
    configs = dict.fromkeys(config for values in CONFIGS.values() for config in values)
    curves = {config: measure(config, models, planned, reference) for config in configs}
    rows = [row for curve in curves.values() for row in curve]
    with (OUT / "snapshot_k_curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with PdfPages(OUT / "snapshot_k_curves.pdf") as pdf:
        for fig in figures(curves):
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
