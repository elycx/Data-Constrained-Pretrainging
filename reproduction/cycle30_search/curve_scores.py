"""CPU replay of the chronological subsets of the original 30 selected snapshots."""
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cim_fine.cim_select import Fits, atomic_json
from design import OUT

DEST = OUT / "validation_curves"
NAMES = ["02", "07", "09", "03"]


def load_array(path, snap, split):
    m = snap[split]
    with (path / f'{split}.f32.zst').open("rb") as f:
        f.seek(m["offset"])
        frame = f.read(m["bytes"])
    raw = subprocess.run(["zstd", "-qdc"], input=frame, stdout=subprocess.PIPE, check=True).stdout
    z = np.frombuffer(raw, np.uint8).reshape(4, -1).T.copy().view(np.float32).ravel()
    assert z.size == m["tokens"] and hashlib.sha256(z).hexdigest() == m["sha256"]
    assert abs(z.mean(dtype=np.float64) + m["nll"]) < 1e-9
    return z


def evaluate(code):
    name = f"m0-{code}-e60"
    path = OUT / "trials" / name
    ref = json.loads((path/"macro_result.json").read_text())["scores"]["equal_cost_60e_30snap"]
    record = json.loads((path/"cycle/complete.json").read_text())
    assert record["identity"] == ref["identity"]
    by_epoch = {s["trained_epochs"]:s for s in record["snapshots"] if s["role"]=="end"}
    snaps = [by_epoch[e] for e in ref["positions"]]
    fit = Fits(np.stack([load_array(path/"cycle", s, "calib") for s in snaps]),
               [f'{name}@{e}' for e in ref["positions"]], DEST/"fits"/name)
    assert fit.backend == "cpu"
    positions = [1,2,3,4,5,6,8,10,12,15,18,21,24,27,30]
    matrix = np.zeros((len(positions), 30))
    for row, k in enumerate(positions):
        matrix[row,:k] = fit.fit(list(range(k)))["weights"] if k < 30 else ref["weights"]
    del fit
    n = snaps[0]["val"]["tokens"]
    sums = np.zeros(len(positions))
    predictions = np.empty((30,n),dtype=np.float64)
    for j,snap in enumerate(snaps):
        predictions[j] = load_array(path/"cycle", snap, "val")
    np.exp(predictions,out=predictions)
    for a in range(0,n,100000):
        sums -= np.log(matrix @ predictions[:,a:a+100000]).sum(axis=1)
    losses = sums/n
    assert abs(losses[-1]-ref["validation_nll"])<1e-9
    assert abs(losses[0]-snaps[0]["val"]["nll"])<1e-9
    rows = [dict(k=k,epoch=ref["positions"][k-1],val_nll=float(val)) for k,val in zip(positions,losses)]
    atomic_json(DEST/f"{name}.json",rows)
    print(name,losses,flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(evaluate,NAMES))
