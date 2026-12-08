"""Compare averaging-gain saturation functions against dense saved snapshot curves."""
from collections import Counter
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

import fit_law as law

OUT = law.OUT
MODELS = ("power", "two exponents", "shifted power", "stretched exponential")
EXTRAS = {
    "power": ([], [], []),
    "two exponents": ([1], [.15], [4]),
    "shifted power": ([1, 1], [.15, .2], [4, 15]),
    "stretched exponential": ([1, 1], [.15, .2], [4, 15]),
}


def config(r):
    return tuple(r[k] for k in ("U", "C", "N", "M"))


def recipe(r):
    return r["U"], r["N"], r["B"]


def gain(x, params, name):
    n, r, m, k, _, _ = x.T
    D, ns, rs, z, F, nd, rd, mu, s = params[:9]
    if name == "power":
        snapshot, deep = 1-k**(-z), 1-1/k
    elif name == "two exponents":
        snapshot, deep = 1-k**(-z), 1-k**(-params[9])
    elif name == "shifted power":
        t = params[10]
        snapshot = 1-(1+(k-1)/t)**(-z)
        deep = 1-(1+(k-1)/t)**(-params[9])
    else:
        t = params[10]
        snapshot = -np.expm1(-((k-1)/t)**z)
        deep = -np.expm1(-((k-1)/t)**params[9])
    return r/(r+s)*(D*n**(-ns)*r**(-rs)*snapshot
                    + F*n**(-nd)*r**(-rd)*(1-1/m)**mu*deep)


def fit(rows, name, initial):
    rows = [r for r in rows if r["k"] > 1]
    x, y = law.inputs(rows), np.array([r["averaging_gain"] for r in rows])
    counts = Counter(config(r) for r in rows)
    w = np.array([1/np.sqrt(counts[config(r)]) for r in rows])
    extra, low, high = EXTRAS[name]
    p0 = np.array(initial + extra)
    lo = np.array([0,-1.5,-1.5,.15,0,-1.5,-1.5,.2,0]+low)
    hi = np.array([1,1.5,.99,4,1,1.5,.99,3,4]+high)
    starts = [p0]
    rng = np.random.default_rng(813)
    for _ in range(5):
        starts.append(np.clip(p0*np.exp(rng.normal(0,.35,len(p0))),lo+1e-8,hi-1e-8))
    trials = [least_squares(lambda p:(gain(x,p,name)-y)*w, p, bounds=(lo,hi),
                            x_scale="jac", max_nfev=1500) for p in starts]
    return min(trials,key=lambda r:r.cost).x


def dense_curves():
    groups = {}
    with (OUT/"snapshot_k_curves.csv").open() as src:
        for row in csv.DictReader(src):
            r = {k:int(row[k]) for k in ("U","C","N","M","k")}
            r.update(B=r["C"]//r["M"], R=float(row["R"]), averaging_gain=float(row["gain_vs_k1"]))
            groups.setdefault(config(r),[]).append(r)
    return groups


def flatten(groups):
    return [r for group in groups for r in group]


def errors(rows, pred):
    y = np.array([r["averaging_gain"] for r in rows])
    return law.metrics(y,pred)


def evaluate(curves, sparse, initial, frozen, name):
    fold_predictions, tail_predictions = [], []
    for held in curves.values():
        train = [r for r in sparse if recipe(r) != recipe(held[0])]
        other = flatten(curve for curve in curves.values() if recipe(curve[0]) != recipe(held[0]))
        train += other
        test = [r for r in held if r["k"] > 1]
        if name == "current frozen":
            fold = tail = frozen
        else:
            fold = fit(train,name,initial)
            tail = fit(train+test[:len(test)//2],name,initial)
        mode = "power" if name == "current frozen" else name
        fold_predictions.extend(zip(test,gain(law.inputs(test),fold,mode)))
        tail_rows = test[len(test)//2:]
        tail_predictions.extend(zip(tail_rows,gain(law.inputs(tail_rows),tail,mode)))
    return fold_predictions, tail_predictions


def main():
    curves = dense_curves()
    original = law.read("validation_points")
    held_configs = set(curves)
    clean = [r for r in original if config(r) not in held_configs]
    saved = json.loads((OUT/"law_summary.json").read_text())["models"]["shared_gate_U0"]["fit"]["gain"]["parameters"]
    terms = law.GAIN_NAMES[:8]+["R_gate_shift"]
    frozen = [saved[k] for k in terms]
    dense = flatten(curves.values())
    all_train = clean+dense
    summary, predictions = {}, {}
    for name in ("current frozen",)+MODELS:
        blocked, tail = evaluate(curves,clean,frozen,frozen,name)
        full_params = frozen if name == "current frozen" else fit(all_train,name,frozen).tolist()
        mode = "power" if name == "current frozen" else name
        summary[name] = {
            "dense_fit":errors(dense,gain(law.inputs(dense),full_params,mode)),
            "recipe_holdout":errors(*map(list,zip(*blocked))),
            "tail_holdout":errors(*map(list,zip(*tail))),
            "parameters":full_params,
        }
        predictions[name] = blocked
        print(name,{k:round(v["RMSE"],6) for k,v in summary[name].items() if k!="parameters"},flush=True)
    winner = min(MODELS,key=lambda n:summary[n]["recipe_holdout"]["RMSE"])
    result = {
        "winner_by_recipe_holdout":winner, "models":summary, "base_parameter_names":terms,
        "extra_parameters":{"two exponents":["deep_k_exponent"],
                            "shifted power":["deep_k_exponent","shared_k_scale"],
                            "stretched exponential":["deep_k_exponent","shared_k_scale"]},
        "notes":["Current frozen benchmark may have seen sparse labels from the held recipes.",
                 "Refits exclude every point with the held curve's (U,N,C/M) from training.",
                 "Tail holdout restores the first half of the target curve only.",
                 "Models keep the baseline and selection gain fixed; scores here are averaging gain only."],
    }
    (OUT/"snapshot_k_shape_fit.json").write_text(json.dumps(result,indent=2)+"\n")
    plot(curves,predictions,summary,winner)


def plot(curves,predictions,summary,winner):
    fig,axes = plt.subplots(3,3,figsize=(12,8.7),layout="constrained",sharey=True)
    fig.suptitle("Snapshot averaging gain · held-recipe predictions",fontsize=19,fontweight="bold")
    for ax,(group,rows) in zip(axes.flat,curves.items()):
        u,c,n,m = group
        ax.plot([r["k"] for r in rows],[r["averaging_gain"] for r in rows],
                "o-",ms=2.8,lw=1.2,color="#263c52",label="Measured")
        for name,style,color in [("current frozen",":","#a46d3d"),("power","--","#748DB9"),
                                 (winner,"-.","#00847E")]:
            if name == "power" and winner == "power" and color == "#748DB9":
                continue
            values = [(r["k"],v) for r,v in predictions[name] if config(r)==group]
            ax.plot([1]+[k for k,v in values],[0]+[v for k,v in values],style,lw=1.5,color=color,label=name)
        ax.set_title(f"U={u/1e6:g}M · C={c:.1e} · N={n/1e6:.1f}M · M={m}",fontsize=9)
        ax.grid(axis="y",color="#e5e9ef")
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=7)
    fig.supxlabel("Executed snapshots k")
    fig.supylabel("Validation NLL gain relative to k=1")
    fig.savefig(OUT/"snapshot_k_shape_holdout.png",dpi=170)
    fig.savefig(OUT/"snapshot_k_shape_holdout.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
