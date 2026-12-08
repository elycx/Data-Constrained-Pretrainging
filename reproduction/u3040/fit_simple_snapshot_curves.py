"""Test whether snapshot-curve errors come from the shape or the amplitude."""
from collections import Counter
import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

import fit_law as law
from fit_snapshot_k_shapes import config, dense_curves, flatten, gain, recipe

OUT = law.OUT
RATIONAL = ("fixed rational", "shared rational", "M-dependent rational")


def shape(k, tau):
    """Saturation normalized to the gain of the first added snapshot."""
    return (1 + tau) * (k - 1) / (k - 1 + tau)


def rational(x, params):
    n, r, m, k, _, _ = x.T
    d, ns, rs, f, nd, rd, mu, s, log_tau, tau_m = params
    amplitude = r/(r+s)*(d*n**(-ns)*r**(-rs)+f*n**(-nd)*r**(-rd)*(1-1/m)**mu)
    return amplitude * shape(k, np.exp(log_tau + tau_m*(1-1/m)))


def fit_rational(rows, model, seed):
    rows = [r for r in rows if r["k"] > 1]
    x = law.inputs(rows)
    y = np.array([r["averaging_gain"] for r in rows])
    counts = Counter(config(r) for r in rows)
    w = np.array([1/np.sqrt(counts[config(r)]) for r in rows])
    initial = [.5*seed[0], seed[1], seed[2], .5*seed[4], seed[5], seed[6], seed[7], seed[8], 0, 0]
    lo = [0,-1.5,-1.5,0,-1.5,-1.5,.2,0,-2,-3]
    hi = [1,1.5,.99,1,1.5,.99,3,4,2,3]
    size = 8 + RATIONAL.index(model)
    rng = np.random.default_rng(721)
    starts = [np.array(initial)]
    starts.extend(np.clip(starts[0]+rng.normal(0,.1,10),np.array(lo)+1e-8,np.array(hi)-1e-8)
                  for _ in range(6))
    fits = [least_squares(lambda p: (rational(x, np.pad(p,(0,10-size)))-y)*w,
                          start[:size],bounds=(lo[:size],hi[:size]),x_scale="jac",
                          max_nfev=1200) for start in starts]
    return np.pad(min(fits,key=lambda f:f.cost).x,(0,10-size))


def fit_shape(curves, use_m):
    rows, anchors = [], []
    for curve in curves:
        first_gain = curve[1]["averaging_gain"]
        rows.extend(curve[2:])
        anchors.extend([first_gain]*len(curve[2:]))
    k = np.array([r["k"] for r in rows])
    m = np.array([r["M"] for r in rows])
    y = np.array([r["averaging_gain"] for r in rows])
    counts = Counter(config(r) for r in rows)
    w = np.array([1/np.sqrt(counts[config(r)]) for r in rows])
    def residual(p):
        tau = np.exp(p[0]+(p[1] if use_m else 0)*(1-1/m))
        return w*(np.array(anchors)*shape(k,tau)-y)
    if use_m:
        return least_squares(residual,[0,0],bounds=([-2,-3],[2,3])).x
    return np.pad(least_squares(residual,[0],bounds=([-2],[2])).x,(0,1))


def main():
    curves = dense_curves()
    raw = {}
    with (OUT/"snapshot_k_curves.csv").open() as source:
        for row in csv.DictReader(source):
            group = tuple(int(row[k]) for k in ("U","C","N","M"))
            raw[group,int(row["k"])] = float(row["calibration_nll"])
    sparse = [r for r in law.read("validation_points") if config(r) not in curves]
    prior = json.loads((OUT/"snapshot_k_shape_fit.json").read_text())["models"]
    seed = prior["current frozen"]["parameters"]
    outputs = []
    for group, curve in curves.items():
        other = [c for c in curves.values() if recipe(c[0]) != recipe(curve[0])]
        training = [r for r in sparse if recipe(r)!=recipe(curve[0])]+flatten(other)
        held = curve[1:]
        x = law.inputs(held)
        predictions = {model:rational(x,fit_rational(training,model,seed)) for model in RATIONAL}
        predictions["current frozen"] = gain(x,seed,"power")
        cal1 = raw[group,1]
        cal2 = cal1-raw[group,2]
        k = x[:,3]
        m = group[-1]
        for mode,use_m in [("shared shape",False),("M-dependent shape",True)]:
            a,b = fit_shape(other,use_m)
            h = shape(k,np.exp(a+b*(1-1/m)))
            predictions["calibration k=2 + "+mode] = cal2*h
            predictions["validation k=2 + "+mode] = curve[1]["averaging_gain"]*h
        predictions["calibration k=2 + 1/k shape"] = cal2*shape(k,1)
        predictions["full calibration curve"] = np.array([cal1-raw[group,r["k"]] for r in held])
        for mode, values in predictions.items():
            for r,value in zip(held,values):
                outputs.append(dict(U=r["U"],C=r["C"],N=r["N"],M=r["M"],k=r["k"],
                                    observed=r["averaging_gain"],method=mode,predicted=float(value)))
    names = list(dict.fromkeys(r["method"] for r in outputs))
    summary = {}
    for name in names:
        data = [r for r in outputs if r["method"]==name and r["k"]>2]
        tail = [r for r in data if r["k"]>=8]
        summary[name] = {label:law.metrics([r["observed"] for r in rows],[r["predicted"] for r in rows])
                         for label,rows in [("k_gt_2",data),("k_ge_8",tail)]}
        print(name, {k:round(v["RMSE"],6) for k,v in summary[name].items()},flush=True)
    full_training = sparse + flatten(curves.values())
    refit = {model:fit_rational(full_training,model,seed).tolist() for model in RATIONAL}
    result = {"scores":summary,"unconditional_parameters":refit,
              "shape_parameters":{"shared":fit_shape(curves.values(),False).tolist(),
                                  "M-dependent":fit_shape(curves.values(),True).tolist()}}
    (OUT/"snapshot_k_simple_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    with (OUT/"snapshot_k_simple_predictions.csv").open("w",newline="") as dst:
        writer=csv.DictWriter(dst,fieldnames=list(outputs[0]))
        writer.writeheader()
        writer.writerows(outputs)
    plot(outputs,curves)


def plot(outputs, curves):
    fig, axes = plt.subplots(3,3,figsize=(12,8.6),layout="constrained",sharey=True)
    fig.suptitle("Snapshot curves · testing shape separately from scale",fontsize=18,fontweight="bold")
    styles = [
        ("current frozen",":","#A27343"),
        ("shared rational","--","#8392B6"),
        ("calibration k=2 + M-dependent shape","-.","#00847E"),
        ("full calibration curve",":","#B3537C"),
    ]
    for ax,(group,curve) in zip(axes.flat,curves.items()):
        u,c,n,m=group
        ax.plot([r["k"] for r in curve],[r["averaging_gain"] for r in curve],"o-",ms=2.6,
                lw=1.25,color="#1C394C",label="Held-out measurement")
        for mode,line,color in styles:
            values=[r for r in outputs if config(r)==group and r["method"]==mode]
            ax.plot([1]+[r["k"] for r in values],[0]+[r["predicted"] for r in values],
                    line,lw=1.6,color=color,label=mode)
        ax.set_title(f"U={u/1e6:g}M · C={c:.1e} · N={n/1e6:.1f}M · M={m}",fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#e5e9ef")
    axes[0,0].legend(frameon=False,fontsize=6.8)
    fig.supxlabel("Executed snapshots k")
    fig.supylabel("Validation NLL gain relative to k=1 (nats)")
    fig.savefig(OUT/"snapshot_k_simple_comparison.png",dpi=170)
    with PdfPages(OUT/"snapshot_k_simple_comparison.pdf") as pdf:
        pdf.savefig(fig)
    plt.close(fig)


if __name__=="__main__":
    main()
