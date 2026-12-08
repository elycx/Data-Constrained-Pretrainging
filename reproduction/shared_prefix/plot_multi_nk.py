"""Plot the best observed validation loss under caps on N times active k."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

from multi_score import OUT, catalog, group_folder, tasks

FINAL_BUDGETS = (100, 160, 180, 230, 250, 260)
FULL_BUDGETS = (150, 300, 600, 900, 1200, 1800)
OUTPUT = OUT / "loss_vs_shared_prefix_by_nk_budget.png"


def final_scores(specs, budgets):
    import numpy as np

    fields = (
        ("calib_selected_final_single_calib_nll", "calib_selected_final_single_val_nll"),
        ("calib_selected_final_pair_calib_nll", "calib_selected_final_pair_val_nll"),
        ("all_final_equal_calib_nll", "all_final_equal_val_nll"),
    )
    with (OUT / "final_snapshot_comparison.csv").open(newline="") as f:
        rows = {row["run_id"]: row for row in csv.DictReader(f)}
    for spec in specs:
        row = rows[spec["run_id"]]
        assert int(row["N"]) == spec["N"]
        # The diagnostic CSV records the chosen singleton's seed and validation
        # loss. Reconstruct its calibration NLL from that snapshot when needed.
        seed = int(row["calib_selected_final_single_seed"])
        manifest = json.loads((group_folder(spec) / f"branch{seed}/complete.json").read_text())
        final = next(snap for snap in manifest["snapshots"] if snap["row"] == spec["recipe_rows"])
        solo = np.memmap(final["calib"]["path"], dtype=np.float32, mode="r")
        row[fields[0][0]] = -solo.mean(dtype=np.float64)
        for budget in budgets:
            cap = min(spec["M"], budget // spec["N"])
            best = min(range(cap), key=lambda i: float(row[fields[i][0]]))
            yield spec, budget, best + 1, float(row[fields[best][1]])


def full_scores(spec, budgets):
    from cim_select import atomic_json, mixture_audit

    folder = group_folder(spec)
    source = (folder / "scores.json").read_bytes()
    identity = dict(score_sha256=hashlib.sha256(source).hexdigest(), budgets=list(budgets))
    cache = folder / "nk_budget_audit.json"
    if cache.is_file():
        receipt = json.loads(cache.read_text())
        if receipt["identity"] == identity:
            return [(spec, budget, k, loss) for budget, k, loss in receipt["points"]]
    result = json.loads(source)
    assert result["spec"] == spec
    candidates = catalog(spec)
    assert len(result["path"]) >= min(len(candidates), max(budgets) // spec["N"])
    fits = []
    for fit in result["path"]:
        active = tuple((j, w) for j, w in zip(fit["subset"], fit["weights"], strict=True) if w > 0)
        assert [candidates[j]["id"] for j in fit["subset"]] == fit["ids"]
        fits.append((fit["loss"], active))
    audits = {}
    rows = []
    for budget in budgets:
        loss, active = min((f for f in fits if len(f[1]) * spec["N"] <= budget),
                           key=lambda f: (f[0], len(f[1])))
        if active not in audits:
            ids, weights = zip(*active)
            calibration = mixture_audit(candidates, ids, weights, "calib")["nll"]
            assert abs(calibration - loss) < 1e-8
            audits[active] = mixture_audit(candidates, ids, weights, "val")["nll"]
        rows.append((spec, budget, len(active), audits[active]))
    atomic_json(cache, dict(identity=identity, points=[row[1:] for row in rows]))
    print("AUDITED", spec["run_id"], flush=True)
    return rows


def plot(rows, budgets, snapshot_source, expected=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    scored = {spec["run_id"]: spec for spec, *_ in rows}
    expected = expected if expected is not None else list(scored.values())
    partial = len(scored) < len(expected)
    prefixes = sorted({spec["prefix_percent"] for spec in expected})
    axis_prefixes = sorted({0, 100, *prefixes})
    measured = {spec["prefix_percent"] for spec in scored.values()}
    missing_endpoints = [p for p in (0, 100) if p not in measured]
    counts = sorted({spec["M"] for spec in expected if spec["M"] > 1})
    sizes = {spec["N"] for spec in expected}
    winners = {}
    coverage_by_point = {}
    for budget in budgets:
        for members in counts:
            for prefix in prefixes:
                actual_members = 1 if prefix == 100 else members
                matches = [(loss, spec["N"], k) for spec, cap, k, loss in rows
                           if (cap, spec["M"], spec["prefix_percent"]) == (budget, actual_members, prefix)]
                assert partial or {n for _, n, _ in matches} == sizes
                assert all(n * k <= budget for _, n, k in matches)
                if matches:
                    winners[budget, members, prefix] = min(matches)
                    coverage_by_point[budget, members, prefix] = len(matches)

    dark, gray, grid = "#182B42", "#4E6074", "#DFE6EF"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": dark,
                         "axes.labelcolor": dark, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": grid, "axes.axisbelow": True,
                         "xtick.color": gray, "ytick.color": gray})
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.97, top=.775, bottom=.16, hspace=.52, wspace=.20)
    fig.text(.10, .933, "Shared prefix under inference budgets", size=24, weight="bold")
    subtitle = f"U = 20M  ·  C = 3 × 10¹⁸ FLOPs  ·  {snapshot_source}"
    if partial:
        subtitle += f"  ·  {len(scored)}/{len(expected)} configurations scored"
    fig.text(.10, .881, subtitle, size=11, color=gray)
    values = [r[0] for r in winners.values()]
    span = max(max(values) - min(values), .01)
    styles = (("#285EB7", "o", "-"), ("#0A7E6C", "D", "--"))
    for ax, budget in zip(axes.flat, budgets, strict=True):
        for prefix in missing_endpoints:
            ax.axvspan(prefix - 4, prefix + 4, facecolor="#F0F3F7", zorder=0)
        for members, (color, marker, linestyle) in zip(counts, styles, strict=True):
            curve = [winners.get((budget, members, p)) for p in prefixes]
            ax.plot(prefixes, [point[0] if point else float("nan") for point in curve],
                    color=color, ls=linestyle, lw=2, label=f"M = {members}")
            for prefix, point in zip(prefixes, curve, strict=True):
                if point is None or prefix == 100:
                    continue
                loss, n, k = point
                complete = coverage_by_point[budget, members, prefix] == len(sizes)
                ax.scatter(prefix, loss, marker=marker, facecolor=color if complete else "white",
                           edgecolor="white" if complete else color, linewidth=1.1, zorder=4)
                neighbor = winners.get((budget, counts[1 - counts.index(members)], prefix))
                above = neighbor is None or loss > neighbor[0] or (loss == neighbor[0] and members == counts[0])
                ax.annotate(f"({n / 1e6:.1f}M, {k})", (prefix, loss),
                            xytext=(0, 8 if above else -8), textcoords="offset points",
                            ha="center", va="bottom" if above else "top", color=color, fontsize=8.3,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=.87, pad=.8))
        endpoint = (budget, counts[0], 100)
        if endpoint in winners:
            loss, n, k = winners[endpoint]
            complete = coverage_by_point[endpoint] == len(sizes)
            ax.scatter(100, loss, marker="o", facecolor=dark if complete else "white",
                       edgecolor="white" if complete else dark, zorder=5)
            ax.annotate(f"({n / 1e6:.1f}M, {k})", (100, loss), xytext=(0, 8),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.3,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.87, pad=.8))
        ax.set(title=f"I = {budget / 1e6:g}M", xlim=(-10, 110), xticks=axis_prefixes,
               xticklabels=[f"{p}%" for p in axis_prefixes],
               ylim=(min(values) - span * .15, max(values) + span * .15))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color=grid)
        ax.tick_params(length=0, pad=6, labelbottom=True, labelleft=True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.095, .852),
               ncols=2, frameon=False, columnspacing=2.5)
    fig.supylabel("Validation NLL (nats)", x=.033, y=.48)
    fig.supxlabel("Shared prefix (% of training compute)", y=.095)
    fig.text(.10, .05, "Each point uses the lowest validation NLL across scored N. Labels show (N, k).",
             size=10, color=gray)
    if partial:
        fig.text(.10, .021, "Open markers: some model sizes are pending. Gaps: no scored model sizes yet.",
                 size=10, color=gray)
    elif missing_endpoints:
        fig.text(.10, .021, "Shaded endpoints await measurements.  0%: independent trajectories.  100%: one trajectory.",
                 size=10, color=gray)
    elif 100 in prefixes:
        fig.text(.10, .021, "0%: independent trajectories.  100%: one trajectory shared by both curves.",
                 size=10, color=gray)
    temp = OUTPUT.with_suffix(f".{os.getpid()}.tmp.png")
    coverage = "partial" if partial else ("interior" if missing_endpoints else "0% through 100%")
    greedy = snapshot_source.startswith("All training snapshots")
    fig.savefig(temp, dpi=190, facecolor="white",
                metadata={"SnapshotSource": snapshot_source, "PrefixCoverage": coverage,
                          "ScoredConfigurations": str(len(scored)), "RequiredConfigurations": str(len(expected))})
    plt.close(fig)
    from PIL import Image

    with OUTPUT.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if OUTPUT.exists():
            with Image.open(OUTPUT) as existing:
                previous_greedy = existing.info.get("SnapshotSource", "").startswith("All training snapshots")
                previous_count = int(existing.info.get("ScoredConfigurations", "0"))
                if previous_greedy and (not greedy or previous_count > len(scored)):
                    temp.unlink()
                    print("PRESERVE_MORE_COMPLETE_PLOT", OUTPUT, flush=True)
                    return
        temp.replace(OUTPUT)
    print(OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("final", "full", "progress"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--endpoints", action="store_true")
    args = parser.parse_args()
    if args.endpoints and args.source == "final":
        parser.error("--endpoints requires full greedy scoring")
    specs = tasks()
    endpoints = []
    if args.endpoints or args.source == "progress":
        from multi_endpoints import endpoint_specs

        endpoints = endpoint_specs()
    budgets = tuple(i * 1_000_000 for i in (FINAL_BUDGETS if args.source == "final" else FULL_BUDGETS))
    if args.source == "final":
        rows = list(final_scores(specs, budgets))
        plot(rows, budgets, "Final snapshots only")
    else:
        expected = specs + endpoints
        scored = expected if args.source == "full" else [
            spec for spec in expected if (group_folder(spec) / "scores.json").is_file()
        ]
        assert scored, "No greedy score files available"
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(lambda spec: full_scores(spec, budgets), scored)
            rows = [row for result in results for row in result]
        plot(rows, budgets, "All training snapshots · weighted greedy", expected)


if __name__ == "__main__":
    main()
