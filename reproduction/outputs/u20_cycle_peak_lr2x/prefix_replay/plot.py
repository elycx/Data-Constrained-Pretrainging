"""Plot validation NLL from initialization to the end of the two original runs."""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from cim_common import BASE, E, U, digest, schedule, targets_at

REPLAY = Path(__file__).resolve().parent
EXPERIMENT = REPLAY.parent
RUN_ID = "d8_B200000000000000000_s0"


def read_json(path):
    return json.loads(path.read_text())


def validate_inputs():
    replay = read_json(REPLAY / "run/complete.json")
    original = read_json(BASE / "runs" / RUN_ID / "complete.json")
    doubled = read_json(EXPERIMENT / "run/complete.json")
    for key in ("run", "data_manifest", "attention_backend"):
        assert replay["identity"][key] == original["identity"][key] == doubled["identity"][key]
    assert replay["identity"]["coverage"] == "pre-cycle replay"
    half, ends, batches = schedule(original["rows"])
    prefix = [(i, b) for i, (a, b) in enumerate(batches, 1)
              if b <= half and (a // E < b // E or b == half)]
    assert replay["rows"] == half and replay["updates"] == prefix[-1][0]
    points = replay["snapshots"]
    assert [(p["update"], p["rows"]) for p in points] == [(0, 0), *prefix]
    val_tokens = original["snapshots"][0]["val"]["tokens"]
    for p in points:
        assert math.isfinite(p["nll"]) and p["epoch"] == targets_at(p["rows"]) / U
        meta = p["val"]
        assert meta["tokens"] == val_tokens
        path = Path(meta["path"])
        assert path.stat().st_size == val_tokens * 4 and digest(path) == meta["sha256"]
    with (EXPERIMENT / "snapshots.csv").open() as file:
        tail = list(csv.DictReader(file))
    assert len(tail) == len(ends) == len(original["snapshots"]) == len(doubled["snapshots"])
    for p, old, new, end in zip(tail, original["snapshots"], doubled["snapshots"], ends, strict=True):
        assert old["row"] == new["row"] == end
        assert int(p["update"]) == old["update"] == new["update"]
        assert float(p["epoch"]) == old["epoch"] == new["epoch"]
        assert old["val"]["tokens"] == new["val"]["tokens"] == val_tokens
    return points, tail


def plot():
    prefix, tail = validate_inputs()
    prefix_epochs = [p["epoch"] for p in prefix]
    prefix_nll = [p["nll"] for p in prefix]
    cycle_start = prefix_epochs[-1]
    tail_epochs = [float(p["epoch"]) for p in tail]
    fig, (overview, detail) = plt.subplots(
        2, 1, figsize=(9.7, 6.9), layout="constrained",
        gridspec_kw={"height_ratios": [1.15, 1]},
    )
    fig.suptitle("Validation NLL from initialization to the final checkpoint",
                 x=.09, ha="left", fontsize=17, weight="bold")
    overview.set_title("U = 20M   ·   C = 2e17 FLOPs   ·   N = 50.9M   ·   seed 0",
                       loc="left", fontsize=10, color="#454d55")
    for ax in (overview, detail):
        ax.axvspan(0, cycle_start, color="#f2f3f5", zorder=0)
        ax.axvline(cycle_start, color="#7b818a", linestyle="--", lw=1)
        ax.plot(prefix_epochs, prefix_nll, "-o", color="#404957", lw=2, ms=3.7,
                label="Replay of common pre-cycle schedule")
        for key, name, color in (
            ("original_val", "Original cycle peak LR", "#1d65a4"),
            ("double_val", "2× cycle peak LR", "#b34c25"),
        ):
            values = [float(p[key]) for p in tail]
            ax.plot(tail_epochs, values, "-o", color=color, lw=2, ms=3.7, label=name)
            ax.plot([cycle_start, tail_epochs[0]], [prefix_nll[-1], values[0]],
                    color=color, ls=":", lw=1.5)
        ax.set(xlabel="Training progress (epochs)", ylabel="Validation NLL (nats)")
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.grid(axis="y", color="#d9dce1", alpha=.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    overview.set(xlim=(-.4, 29.3))
    overview.annotate("Cycle starts at 14.43 epochs", xy=(cycle_start, .83),
                      xycoords=("data", "axes fraction"), xytext=(8, 0),
                      textcoords="offset points", color="#515862", fontsize=9, va="center")
    handles, names = overview.get_legend_handles_labels()
    handles.append(Line2D([], [], color="#7b818a", ls=":", lw=1.5))
    names.append("Connection from replay to original runs")
    overview.legend(handles, names, loc="center right", frameon=False, fontsize=9)

    detail.set_title("Late-training detail", loc="left", fontsize=10)
    detail_values = [v for e, v in zip(prefix_epochs, prefix_nll) if e >= 11.7]
    detail_values.extend(float(row[k]) for row in tail for k in ("original_val", "double_val"))
    detail.set(xlim=(11.7, 29.3), ylim=(min(detail_values) - .012, max(detail_values) + .012))
    fig.savefig(EXPERIMENT / "full_validation_curve.png", dpi=180, facecolor="white")
    print(f"Verified {len(prefix)} replay points and {len(tail)} points per original run.")
    print(f"Replay NLL {prefix_nll[0]:.6f} at initialization and {prefix_nll[-1]:.6f} at epoch {cycle_start:.6f}.")


if __name__ == "__main__":
    plot()
