"""Fit the full weighted-greedy snapshot path on calibration data."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cim_common import atomic_json, digest
from cim_fine.cim_select import SOLVER, Fits, greedy
from recipe import ENDS, OUT, PEAKS, RECIPE


class ProgressFits(Fits):
    last_size = 0

    def fit(self, subset):
        if len(subset) > self.last_size:
            self.last_size = len(subset)
            print(f"FITTING k={self.last_size}/{len(self.ids)}", flush=True)
        return super().fit(subset)


def cpu_greedy(fits, workers):
    # Candidate subsets at a fixed k are independent. Keep the same ordering,
    # tie break, full-calibration objective and KKT gate as the GPU solver.
    chosen = [int(np.argmin(fits.singles))]
    path, trace = [dict(fits.fit(chosen), strategy="greedy-1")], []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for size in range(2, len(fits.ids) + 1):
            subsets = [chosen + [j] for j in range(len(fits.ids)) if j not in chosen]
            trials = sorted(executor.map(fits.fit, subsets), key=lambda r: (r["loss"], r["ids"]))
            best = trials[0]
            assert best["loss"] <= path[-1]["loss"] + 1e-7
            chosen = best["subset"]
            path.append(dict(best, strategy=f"greedy-{size}"))
            trace.append(dict(size=size, best=best["loss"],
                              runner_up=trials[1]["loss"] if len(trials) > 1 else None))
    return path, trace


def fit(phase, workers):
    folder = OUT / phase
    training = json.loads((folder / "complete.json").read_text())
    assert training["identity"]["common"]["recipe"] == RECIPE
    assert training["identity"]["cycle_peak"] == PEAKS[phase]
    assert [s["row"] for s in training["snapshots"]] == ENDS
    manifest = dict(training_sha256=digest(folder / "complete.json"), solver=SOLVER,
                    fit_code_sha256=digest(Path(__file__)))
    destination = folder / "weighted_greedy.json"
    if destination.exists():
        assert json.loads(destination.read_text())["manifest"] == manifest
        print("PRESERVE_FIT", phase, flush=True)
        return

    arrays, ids = [], []
    for snapshot in training["snapshots"]:
        meta = snapshot["calib"]
        path = Path(meta["path"])
        assert path.stat().st_size == meta["tokens"] * 4 and digest(path) == meta["sha256"]
        arrays.append(np.memmap(path, dtype=np.float32, mode="r"))
        ids.append(f"{phase}:s{snapshot['index']:03d}")
    fits = ProgressFits(np.stack(arrays), ids, folder / "fits")
    print(f"FIT_BACKEND {phase} {fits.backend}", flush=True)
    path, trace = greedy(fits, len(ids)) if fits.backend == "cuda" else cpu_greedy(fits, workers)
    assert len(path) == len(ENDS)
    atomic_json(destination, dict(manifest=manifest, path=path, trace=trace))
    print(f"COMPLETE_FIT {phase} kmax={len(path)} new_fits={fits.calls}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=PEAKS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    fit(args.phase, args.workers)
