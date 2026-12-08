"""Plot matched shared-prefix scores under inference budgets measured by N*k."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from plan import BUDGET, DEPTH, MODELS, ROOT, U, output_for_depth
from rescore_matched import DEPTHS, FRACTIONS, RESULTS

BUDGETS = (150_000_000, 300_000_000, 600_000_000, 1_200_000_000,
           2_400_000_000, 4_800_000_000)
DATA_SIZES = (20_000_000, 30_000_000)


def short_scores_path(u, depth):
    if depth == 9:
        base = ROOT / ("reproduction/outputs/u20_shared_prefix_c8e17" if u == 20_000_000
                       else "reproduction/outputs/u30_shared_prefix_joint_c8e17/d9")
        return base / "p10/matched/scores.json"
    return RESULTS / f"U{u}/d{depth}/p10/matched/scores.json"


def score_short():
    from rescore_matched import evaluate, stratified
    from score import catalog

    assert DEPTH in (7, 11)
    ref = RESULTS / f"U{U}/d{DEPTH}/p00/matched/scores.json"
    pool = json.loads(ref.read_text())[0]["pool"]
    candidates = stratified(catalog(10), pool)
    evaluate(candidates, short_scores_path(U, DEPTH).parent,
             dict(U=U, depth=DEPTH, prefix=10, comparison="matched", variant="all"))


def report(preview):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    sizes = {int(model["depth"]): int(model["N_paper"]) for model in MODELS}
    raw = defaultdict(list)
    with (RESULTS / "comparison.csv").open() as source:
        for row in csv.DictReader(source):
            if (row["comparison"], row["variant"]) == ("matched", "all"):
                raw[int(row["U"]), int(row["prefix"])].append(row)
    for u in DATA_SIZES:
        for depth in ((9,) if preview else DEPTHS):
            selected = json.loads(short_scores_path(u, depth).read_text())
            pool = {int(r["pool"]) for r in raw[u, 0] if int(r["depth"]) == depth}
            assert all((r["U"], r["depth"], r["prefix"]) == (u, depth, 10) and
                       r["pool"] in pool for r in selected)
            raw[u, 10].extend(selected)

    rows = []
    prefixes = tuple(sorted((*FRACTIONS, 10)))
    for u in DATA_SIZES:
        for budget in BUDGETS:
            for prefix in prefixes:
                candidates = []
                for r in raw[u, prefix]:
                    n, k = sizes[int(r["depth"])], int(r["k"])
                    if n*k <= budget:
                        candidates.append(dict(N=n, k=k, Nk=n*k, k_cap=int(r["k_cap"]),
                                               pool=int(r["pool"]),
                                               calibration_nll=float(r["calibration_nll"]),
                                               validation_nll=float(r["validation_nll"])))
                assert len({r["N"] for r in candidates}) == (1 if preview and prefix==10 else 3)
                best = min(candidates, key=lambda r: (r["calibration_nll"], r["Nk"]))
                rows.append(dict(U=u, C=BUDGET, shared_pct=prefix, M=1 if prefix==100 else 2,
                                 I_Nk=budget, **best))
    stem = "matched_best_n_under_nk_10pct" + ("_preview" if preview else "")
    with (RESULTS / f"{stem}.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12.3, 4.8), layout="constrained")
    colors = ("#7862a1", "#006fa4", "#008878", "#a16822", "#ba503d", "#424952")
    markers = ("o", "s", "^", "D", "v", "P")
    for u, ax in zip(DATA_SIZES, axes):
        for budget, color, marker in zip(BUDGETS, colors, markers):
            curve = [r for r in rows if r["U"] == u and r["I_Nk"] == budget]
            y = [r["validation_nll"] for r in curve]
            ax.plot(prefixes, y, color=color, lw=1.65, label=f"{budget/1e9:g}B")
            ax.scatter([p for p in prefixes if not (preview and p==10)],
                       [v for p,v in zip(prefixes,y) if not (preview and p==10)],
                       c=color, marker=marker, s=24)
            if preview:
                ax.scatter([10], [y[prefixes.index(10)]], edgecolors=color,
                           facecolors="white", marker=marker, s=28, zorder=4)
        ax.set(title=f"U = {u//10**6}M", xticks=prefixes, xlim=(-3,103))
        ax.set_xlabel("Shared compute (100% = one trajectory)")
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="y", color="#e4e9ee")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Validation NLL (nats)")
    axes[1].legend(title="Inference cap I on N × k", ncols=3, frameon=False, loc="upper right")
    title = ("Inference caps across shared compute · preview (10% only at N=64.8M)"
             if preview else "Best model size under each inference cap")
    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.savefig(RESULTS / f"{stem}.png", dpi=185)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("score", "report", "preview"))
    mode = parser.parse_args().mode
    if mode == "score":
        score_short()
    else:
        report(mode == "preview")
