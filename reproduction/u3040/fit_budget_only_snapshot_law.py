"""Fit averaging gains from U, C, N, M, k, using recipe-blocked evaluation."""
from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

import fit_law as law
from fit_snapshot_k_shapes import config, dense_curves, flatten, gain, recipe

OUT = law.OUT
MODELS = {
    "original shape": (),
    "two powers": ("deep exponent",),
    "shared power": (),
    "shared power + M": ("shape M",),
    "shared power + R": ("shape R",),
    "shared power + M,R": ("shape M", "shape R"),
    "shared rational + M,R": ("shape M", "shape R"),
    "shared power + U amplitude": ("U amplitude",),
    "shared power + M,R + U amplitude": ("shape M", "shape R", "U amplitude"),
}
EXTRA = {
    "deep exponent": (1,.15,4),
    "shape M": (0,-2,2),
    "shape R": (0,-1,1),
    "U amplitude": (0,-1,1),
}


def predict(x, params, name):
    n, r, m, k, _, u = x.T
    d, ns, rs, z, f, nd, rd, mu, s = params[:9]
    extra = dict(zip(MODELS[name],params[9:]))
    s_amp = d*n**(-ns)*r**(-rs)
    d_amp = f*n**(-nd)*r**(-rd)*(1-1/m)**mu
    if name in ("original shape","two powers"):
        return r/(r+s)*(s_amp*(1-k**(-z))
                         +d_amp*(1-k**(-extra.get("deep exponent",1))))
    rate = z*np.exp(extra.get("shape M",0)*(1-1/m)+extra.get("shape R",0)*np.log(r))
    if "rational" in name:
        curve = (k-1)/(k-1+rate)
    else:
        curve = -np.expm1(-rate*np.log(k))
    return r/(r+s)*(s_amp+d_amp)*u**extra.get("U amplitude",0)*curve


def fit(rows, name, seed):
    rows = [r for r in rows if r["k"] > 1]
    x = law.inputs(rows)
    y = np.array([r["averaging_gain"] for r in rows])
    counts = Counter(config(r) for r in rows)
    weights = np.array([1/np.sqrt(counts[config(r)]) for r in rows])
    initial = list(seed)
    lo = [0,-1.5,-1.5,.15,0,-1.5,-1.5,.2,0]
    hi = [1,1.5,.99,4,1,1.5,.99,3,4]
    for term in MODELS[name]:
        value, lower, upper = EXTRA[term]
        initial.append(value)
        lo.append(lower)
        hi.append(upper)
    rng = np.random.default_rng(555)
    starts = [initial]
    for _ in range(4):
        starts.append(np.clip(initial+rng.normal(0,.1,len(initial)),np.array(lo)+1e-8,np.array(hi)-1e-8))
    fits = [least_squares(lambda p: (predict(x,p,name)-y)*weights, x0,
                          bounds=(lo,hi), x_scale="jac", max_nfev=1200) for x0 in starts]
    return min(fits,key=lambda f:f.cost).x


def evaluate(rows, pred):
    actual = [r["averaging_gain"] for r in rows]
    use_tail = [j for j,r in enumerate(rows) if r["k"] >= 8]
    return {
        "all":law.metrics(actual,pred),
        "k_ge_8":law.metrics(np.array(actual)[use_tail],np.array(pred)[use_tail]),
    }


def cv(data, tests, name, seed, block):
    rows, predictions = [], []
    for value in dict.fromkeys(block(test) for test in tests):
        train = [r for r in data if block(r) != value]
        hold = [r for r in tests if block(r) == value and r["k"] > 1]
        params = fit(train,name,seed)
        rows.extend(hold)
        predictions.extend(predict(law.inputs(hold),params,name))
    return evaluate(rows,predictions), list(zip(rows,predictions))


def main():
    curves = dense_curves()
    dense = flatten(curves.values())
    others = [r for r in law.read("validation_points") if config(r) not in curves]
    data = others+dense
    fit_params = json.loads((OUT/"snapshot_k_shape_fit.json").read_text())
    seed = fit_params["models"]["current frozen"]["parameters"]

    summary, held_predictions = {}, {}
    for name in MODELS:
        recipe_score, predictions = cv(data,dense,name,seed,recipe)
        held_predictions[name] = predictions
        u_score, _ = cv(data,data,name,seed,lambda r:r["U"])
        params = fit(data,name,seed)
        summary[name] = dict(recipe_holdout=recipe_score, dataset_holdout=u_score,
                             parameters=params.tolist(), extra_parameters=MODELS[name])
        print(name,*(round(s["RMSE"],6) for s in
                     (recipe_score["all"],recipe_score["k_ge_8"],u_score["all"])),flush=True)
    winner = min(MODELS,key=lambda name:summary[name]["recipe_holdout"]["all"]["RMSE"])
    selected = "shared power + R"
    result = dict(best_recipe_holdout=winner,parsimonious_candidate=selected,models=summary,
                  base_parameter_names=fit_params["base_parameter_names"],
                  inputs=["U","C","N","M","k"],
                  notes=["R is a preplanned recipe input derived from the training budget and model cost.",
                         "Only measured validation gains are used as training targets.",
                         "No configuration-specific outcomes are supplied to the predictor.",
                         "No dense points are duplicated by the sparse data."])
    (OUT/"snapshot_k_budget_only_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    plot(curves,held_predictions,selected,seed)


def plot(curves,predictions,winner,seed):
    fig, axes = plt.subplots(3,3,figsize=(12,8.5),layout="constrained",sharey=True)
    fig.suptitle("Averaging gain predicted from training budgets · held recipes",
                 fontsize=19,fontweight="bold")
    for ax,(group,curve) in zip(axes.flat,curves.items()):
        u,c,n,m = group
        kk = [r["k"] for r in curve]
        ax.plot(kk,[r["averaging_gain"] for r in curve],"o-",ms=2.6,lw=1.2,
                color="#1C394C",label="Measured")
        candidates = [("original shape","--","#8694B4")]
        if winner != "original shape":
            candidates.append((winner,"-.","#00847E"))
        for name,style,color in candidates:
            pairs=sorted((r["k"],v) for r,v in predictions[name] if config(r)==group)
            ax.plot([1]+[k for k,_ in pairs],[0]+[v for _,v in pairs],style,color=color,label=name)
        ax.plot(kk,gain(law.inputs(curve),seed,"power"),":",color="#A27343",label="Frozen current law")
        ax.set_title(f"U={u/1e6:g}M · C={c:.1e} · N={n/1e6:.1f}M · M={m}",fontsize=9)
        ax.grid(axis="y",color="#e5e9ef")
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=7)
    fig.supxlabel("Executed snapshots k")
    fig.supylabel("Validation NLL gain relative to k=1 (nats)")
    fig.savefig(OUT/"snapshot_k_budget_only_holdout.pdf")
    fig.savefig(OUT/"snapshot_k_budget_only_holdout.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
