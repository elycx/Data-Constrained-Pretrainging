"""Compare 15-parameter full-loss laws against the 20-parameter shared-power law."""
from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

import fit_law as law
from fit_budget_only_snapshot_law import predict as gain_value
from fit_snapshot_k_shapes import config, dense_curves, flatten, recipe

OUT = law.OUT
GAIN_MODE = "shared power + R"
BASE_SEED = [3.88,.33,.5,.19,.95,.00044,.27,2.5,.5]
BASE_LO = [0,0,.01,0,.01,0,0,0,0]
BASE_HI = [5,5,2,5,2,5,3,3,8]
GAIN_LO = [0,-1.5,-1.5,.15,0,-1.5,-1.5,.2,0,-1]
GAIN_HI = [1,1.5,.99,4,1,1.5,.99,3,4,1]

# Fixed coefficients are explicit. "tie" assigns the cross-trajectory R exponent
# to the snapshot R exponent, costing no independent parameter.
SPECS = {
    "reference 20": ({}, {}, True),
    "8 base + 7 gain": ({6:0}, {1:0,5:0,7:1}, False),
    "8 base + 7 gain, tie R": ({6:0}, {1:0,7:1,6:"tie"}, False),
    "8 base + 6 gain": ({6:0}, {1:0,5:0,7:1,9:0}, True),
    "8 base + 6 gain, tie R": ({6:0}, {1:0,5:0,7:1,6:"tie"}, True),
    "7 base + 8 gain": ({6:0,7:0}, {1:0,7:1}, False),
    "7 base + 7 gain": ({6:0,7:0}, {1:0,5:0,7:1}, True),
    "7 base + 7 gain, tie R": ({6:0,7:0}, {1:0,7:1,6:"tie"}, True),
    "7 base + 8 gain, fixed U penalty": ({6:0,8:.4}, {1:0,7:1}, False),
    "7 base + 7 gain, fixed U penalty": ({6:0,8:.4}, {1:0,5:0,7:1}, True),
}


def optimize(residual, seed, low, high, fixed, starts):
    seed,low,high = map(np.asarray,(seed,low,high))
    free = [i for i in range(len(seed)) if i not in fixed]

    def unpack(x):
        all_params = seed.copy()
        all_params[free] = x
        for j,value in fixed.items():
            all_params[j] = all_params[2] if value == "tie" else value
        return all_params

    rng = np.random.default_rng(921)
    initials = [seed[free]]
    for _ in range(starts-1):
        nearby = seed[free]+rng.normal(0,.18,len(free))*np.maximum(abs(seed[free]),.1)
        initials.append(np.clip(nearby,low[free]+1e-8,high[free]-1e-8))
    fits = [least_squares(lambda x:residual(unpack(x)),initial,
                          bounds=(low[free],high[free]),x_scale="jac",max_nfev=2000)
            for initial in initials]
    return unpack(min(fits,key=lambda f:f.cost).x)


def fit(points, bases, configs, spec, gain_seed, starts):
    base_fixed,gain_fixed,selection = spec
    keys = {recipe(r) for r in points}
    recipes = [r for r in bases if recipe(r) in keys]
    x = law.inputs(recipes)
    y = np.log([r["single_val"] for r in recipes])
    weight = np.array([r["B"] for r in recipes],dtype=float)
    weight /= weight.mean()

    def base_residual(p):
        z = np.log(law.base_value(x,p))-y
        abs_z = np.abs(z)
        huber = np.where(abs_z<=.001,.5*z*z,.001*(abs_z-.0005))
        return np.sign(z)*np.sqrt(2*weight*huber)

    base = optimize(base_residual,BASE_SEED,BASE_LO,BASE_HI,base_fixed,starts)
    averaging = [r for r in points if r["k"]>1]
    xx = law.inputs(averaging)
    yy = np.array([r["averaging_gain"] for r in averaging])
    counts = Counter(config(r) for r in averaging)
    weights = np.array([1/np.sqrt(counts[config(r)]) for r in averaging])
    gain = optimize(lambda p: (gain_value(xx,p,GAIN_MODE)-yy)*weights,
                    gain_seed,GAIN_LO,GAIN_HI,gain_fixed,starts)
    settings = {config(r) for r in points}
    h = law.fit_selection([r for r in configs if config(r) in settings]) if selection else 0
    return base,gain,h


def predict(rows, fit_params):
    base,gain,h = fit_params
    x = law.inputs(rows)
    benefit = gain_value(x,gain,GAIN_MODE)
    return law.base_value(x,base)-h*(1-1/x[:,2])-benefit, benefit


def scores(rows, pred):
    y = np.array([r["validation_nll"] for r in rows])
    long = np.array([r["R"]>=8 for r in rows])
    return {"all":law.metrics(y,pred),"R_ge_8":law.metrics(y[long],np.array(pred)[long])}


def main():
    points = law.read("validation_points")
    bases = law.read("single_seed0_recipes")
    configs = law.read("configurations")
    curves = dense_curves()
    dense = flatten(curves.values())
    sparse = [r for r in points if config(r) not in curves]
    fit_summary=json.loads((OUT/"snapshot_k_budget_only_summary.json").read_text())
    gain_seed=fit_summary["models"][GAIN_MODE]["parameters"]
    results = {}
    for name,spec in SPECS.items():
        count = 19-len(spec[0])-len(spec[1])+int(spec[2])
        assert count == (20 if name=="reference 20" else 15)
        full = fit(sparse+dense,bases,configs,spec,gain_seed,12)
        entry = {"parameters":count,"pooled":scores(points,predict(points,full)[0]),
                 "coefficients":{"base":full[0].tolist(),"gain":full[1].tolist(),"selection_H":full[2]},
                 "fixed_base":spec[0],"fixed_gain":spec[1],"cv":{}}
        for split in ("C","recipe5","U"):
            groups = [law.group(r,split) for r in points]
            p = np.empty(len(points))
            for key in dict.fromkeys(groups):
                train = [r for r in sparse+dense if law.group(r,split)!=key]
                indices = [i for i,g in enumerate(groups) if key==g]
                held = [points[i] for i in indices]
                pars = fit(train,bases,configs,spec,gain_seed,5)
                p[indices] = predict(held,pars)[0]
            entry["cv"][split] = scores(points,p)
            if split == "C":
                entry["C_selection"] = law.ranking(points,p)[0]
        d_actual,d_pred=[],[]
        for held in curves.values():
            key = recipe(held[0])
            train = [r for r in sparse+dense if recipe(r)!=key]
            test = [r for r in held if r["k"]>1]
            pars = fit(train,bases,configs,spec,gain_seed,5)
            d_actual.extend(r["averaging_gain"] for r in test)
            d_pred.extend(predict(test,pars)[1])
        entry["k_curve_gain"] = law.metrics(d_actual,d_pred)
        results[name]=entry
        print(name, count,
              *(round(entry["cv"][s]["all"]["RMSE"],6) for s in ("C","recipe5","U")),
              round(entry["k_curve_gain"]["RMSE"],6),flush=True)
    (OUT/"compact_law_comparison.json").write_text(json.dumps(results,indent=2)+"\n")
    plot(results)


def plot(results):
    fig,axes = plt.subplots(1,2,figsize=(12,5),layout="constrained",sharey=True)
    y = np.arange(len(results))
    for offset,split,color in [(-.16,"C","#41788E"),(.16,"recipe5","#00847E")]:
        axes[0].barh(y+offset,[v["cv"][split]["all"]["RMSE"] for v in results.values()],
                     height=.28,label=split,color=color)
    axes[0].set(yticks=y,yticklabels=list(results),xlabel="Final NLL RMSE",title="Blocked validation")
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False)
    axes[1].barh(y,[v["k_curve_gain"]["RMSE"] for v in results.values()],height=.62,color="#C5652B")
    axes[1].set(xlabel="Averaging-gain RMSE",title="Whole snapshot curve held out")
    fig.suptitle("Parameter ablation · full loss and snapshot-curve accuracy",fontsize=17,fontweight="bold")
    fig.savefig(OUT/"compact_law_comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
